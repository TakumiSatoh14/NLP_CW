"""
Baseline RAG: BM25 top-k over the pooled corpus -> Mistral reads -> short answer.

    export MISTRAL_API_KEY=...
    # development (default split): fixed held-out subset of TRAIN
    python rag_baseline.py --split train_holdout --k 5 --run_name bm25_k5
    # quick cheap smoke test first
    python rag_baseline.py --split train_holdout --k 5 --limit 20 --run_name smoke
    # final, once, after the method is frozen
    python rag_baseline.py --split dev --k 5 --run_name bm25_k5

Outputs (in runs/<split>/<run_name>/):
    pred.json      official HotpotQA format {"answer": {id: ans}, "sp": {id: []}}
    cache.jsonl    one line per question (resumable; reruns skip finished ids)
    config.json    every setting used (for the report / reproducibility)
"""
import argparse
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from common import BM25Retriever, load_corpus, load_split

SYSTEM_PROMPT = (
    "You answer questions using only the provided Wikipedia paragraphs. "
    "Give the shortest possible answer: an entity, date, number or short phrase, "
    "not a sentence. If the question is a yes/no question, answer exactly 'yes' or 'no'. "
    "Reply in the format:\nAnswer: <answer>"
)

# closed-book: same answer-format instructions, no paragraphs (measures parametric knowledge)
CLOSED_BOOK_PROMPT = (
    "Answer the question from your own knowledge. "
    "Give the shortest possible answer: an entity, date, number or short phrase, "
    "not a sentence. If the question is a yes/no question, answer exactly 'yes' or 'no'. "
    "Reply in the format:\nAnswer: <answer>"
)


def gold_paragraphs(ex):
    """Oracle evidence: the gold paragraphs from the example's own context.
    Uses supporting-fact titles -> ONLY allowed on train_holdout (analysis upper bound)."""
    gold = set(ex["supporting_facts"]["title"])
    ctx = ex["context"]
    return [{"title": t, "text": "".join(s)}
            for t, s in zip(ctx["title"], ctx["sentences"]) if t in gold]


def format_context(docs):
    return "\n\n".join(f"[{i+1}] {d['title']}\n{d['text'].strip()}" for i, d in enumerate(docs))


def build_prompt(question, docs):
    return f"Paragraphs:\n{format_context(docs)}\n\nQuestion: {question}"


def parse_answer(text):
    m = re.search(r"Answer:\s*(.+)", text, flags=re.I | re.S)
    ans = (m.group(1) if m else text).strip().split("\n")[0]
    return ans.strip().strip('."\'').strip()


# ---------------------------------------------------------------- LLM client
def make_llm(model, temperature, max_tokens, dry_run=False):
    if dry_run:  # no API calls: answers with the top paragraph's title (pipeline test only)
        def call(system, user):
            title = user.split("\n")[1] if "\n" in user else ""
            return {"text": f"Answer: {title}", "prompt_tokens": 0, "completion_tokens": 0}
        return call

    try:
        from mistralai import Mistral          # SDK v1.x
    except ImportError:
        from mistralai.client import Mistral   # SDK v2+/v3+
    client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])

    def call(system, user):
        for attempt in range(12):
            limiter.wait()
            try:
                r = client.chat.complete(
                    model=model, temperature=temperature, max_tokens=max_tokens,
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": user}])
                return {"text": r.choices[0].message.content,
                        "prompt_tokens": r.usage.prompt_tokens,
                        "completion_tokens": r.usage.completion_tokens}
            except Exception as e:  # rate limits / transient errors -> back off
                wait = min(60, 2 ** attempt) + random.random()
                is_429 = "429" in str(e)
                if not is_429 or attempt >= 2:
                    tqdm.write(f"API error ({'429 rate limit' if is_429 else str(e)[:80]}), "
                               f"retry in {wait:.0f}s")
                time.sleep(wait)
        raise RuntimeError("Mistral API failed 12 times in a row; rerun to resume from cache")
    return call


class RateLimiter:
    """Global (all threads) cap on requests per second."""
    def __init__(self, rps):
        self.interval, self.next_t, self.lock = 1.0 / rps, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next_t)
            self.next_t = t + self.interval
        time.sleep(max(0.0, t - now))


limiter = RateLimiter(1.0)  # replaced in main() from --rps


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train_holdout", "dev"], default="train_holdout")
    ap.add_argument("--mode", choices=["rag", "closed_book", "oracle"], default="rag",
                    help="rag: BM25 top-k | closed_book: no paragraphs | oracle: gold paragraphs")
    ap.add_argument("--k", type=int, default=5, help="paragraphs given to the reader (rag mode)")
    ap.add_argument("--model", default="mistral-small-latest")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2, help="parallel API calls")
    ap.add_argument("--rps", type=float, default=1.0,
                    help="max requests/second across all workers (lower it if you see 429s)")
    ap.add_argument("--limit", type=int, help="only the first N questions (smoke tests)")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--corpus", default="corpus.jsonl")
    ap.add_argument("--index_dir", default="bm25_index")
    ap.add_argument("--dry_run", action="store_true", help="no API calls (pipeline test)")
    ap.add_argument("--mock", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.split == "dev":
        if args.mode == "oracle":
            raise SystemExit("oracle mode feeds gold labels to the model; not allowed on Dev.")
        print("WARNING: Dev run. Only run the FINALISED method on Dev.")

    out_dir = os.path.join("runs", args.split, args.run_name)
    os.makedirs(out_dir, exist_ok=True)
    json.dump(vars(args), open(os.path.join(out_dir, "config.json"), "w"), indent=2)

    data = load_split(args.split, mock=args.mock)
    if args.limit:
        data = data[: args.limit]

    if args.mode == "rag":
        corpus = load_corpus(args.corpus)
        retriever = BM25Retriever(corpus, cache_dir=args.index_dir)
        ids, _ = retriever.search([ex["question"] for ex in data], k=args.k)
    else:
        ids = [None] * len(data)

    # resume: skip questions already answered in a previous (interrupted) run
    cache_path = os.path.join(out_dir, "cache.jsonl")
    done = {}
    if os.path.exists(cache_path):
        for line in open(cache_path):
            r = json.loads(line)
            done[r["id"]] = r
    todo = [(ex, row) for ex, row in zip(data, ids) if ex["id"] not in done]
    print(f"{len(data)} questions, {len(done)} cached, {len(todo)} to run")

    global limiter
    limiter = RateLimiter(args.rps)
    llm = make_llm(args.model, args.temperature, args.max_tokens, args.dry_run)
    lock = threading.Lock()

    def work(ex, row):
        if args.mode == "rag":
            docs = [corpus[int(i)] for i in row]
        elif args.mode == "oracle":
            docs = gold_paragraphs(ex)
        else:
            docs = []
        if args.mode == "closed_book":
            out = llm(CLOSED_BOOK_PROMPT, f"Question: {ex['question']}")
        else:
            out = llm(SYSTEM_PROMPT, build_prompt(ex["question"], docs))
        rec = {"id": ex["id"], "answer": parse_answer(out["text"]), "raw": out["text"],
               "retrieved": [d["title"] for d in docs],
               "prompt_tokens": out["prompt_tokens"], "completion_tokens": out["completion_tokens"]}
        with lock, open(cache_path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    with ThreadPoolExecutor(args.workers) as pool:
        futs = [pool.submit(work, ex, row) for ex, row in todo]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="answering"):
            r = fut.result()
            done[r["id"]] = r

    pred = {"answer": {ex["id"]: done[ex["id"]]["answer"] for ex in data},
            "sp": {ex["id"]: [] for ex in data}}   # no supporting-fact prediction (optional)
    json.dump(pred, open(os.path.join(out_dir, "pred.json"), "w"), indent=1, ensure_ascii=False)

    pt = sum(done[ex["id"]]["prompt_tokens"] for ex in data)
    ct = sum(done[ex["id"]]["completion_tokens"] for ex in data)
    print(f"saved {out_dir}/pred.json | tokens: prompt={pt:,} completion={ct:,} "
          f"(avg {pt/len(data):.0f} prompt tokens/question)")


if __name__ == "__main__":
    main()
