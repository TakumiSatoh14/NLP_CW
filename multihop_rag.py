"""
MHR-Harness: our multi-hop RAG system for HotpotQA.

It builds on the single-hop BM25 baseline (rag_baseline.py), following the
Tools -> Skills -> Harness structure from Weeks 9-10:
  - Tools:   BM25 search over the 509k-paragraph corpus, and the Mistral API
  - Skills:  small steps that use the tools (decide, search again, answer)
  - Harness: the code that runs the skills in order for each question

How the full method (--mode adaptive) answers a question:
  1. BM25 finds the top k1 paragraphs (hop 1).
  2. Call 1: the LLM reads them and decides if they are enough to answer.
     If yes, it answers straight away and we stop (only 1 call).
  3. If not, it names the missing entity and a short search query.
     We look the entity up by Wikipedia title and also run BM25 on the query,
     adding k2 new paragraphs (hop 2).
  4. Call 2: the LLM answers with step-by-step reasoning (CoT) over all
     the paragraphs.

Modes (--mode):
    adaptive          the full method described above
    always_2hop       ablation: no "enough?" check, always does hop 2
    cot_only          ablation: CoT answer from hop 1 only, no second search
    direct_from_cache ablation: reuses the paragraphs found by a previous
                      2-hop run (--retrieval_cache), but answers directly
                      without CoT (same prompt as rag_baseline.py)
    direct_bm25       baseline: BM25 top-k1 and a direct answer, no CoT

Usage:
    export MISTRAL_API_KEY=...

    # Test the pipeline without any API calls
    python multihop_rag.py --mode adaptive --limit 20 --dry_run --run_name dry_test

    # Development and ablations on the 2,000 training holdout questions
    python multihop_rag.py --split train_holdout --mode adaptive --k1 5 --k2 5 \
        --run_name mhr_adaptive

    # Final evaluation on dev (run once, with the final method)
    python multihop_rag.py --split dev --mode adaptive --k1 5 --k2 5 \
        --run_name mhr_adaptive

    --split train_tune gives 40 other training questions, used only to check
    that the prompts and JSON output work before running the real experiments.

Each run writes to runs/<split>/<run_name>/:
    pred.json    predictions in the official HotpotQA format
                 {"answer": {id: answer}, "sp": {id: []}}
    cache.jsonl  one line per answered question. If a run stops, running it
                 again skips the questions that are already done.
    config.json  all settings, plus a summary of API calls and tokens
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

from common import BM25Retriever, HOLDOUT_FILE, load_corpus, load_split, load_api_key
from rag_baseline import SYSTEM_PROMPT as DIRECT_SYSTEM_PROMPT, build_prompt as build_direct_prompt, parse_answer as parse_direct_answer

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
# REASON_AND_GATE_SYSTEM: call 1 in adaptive mode (enough to answer, or search?)
# ALWAYS_QUERY_SYSTEM:    call 1 in always_2hop mode (always write a hop-2 query)
# COT_SYNTHESIS_SYSTEM:   final answer with step-by-step reasoning

REASON_AND_GATE_SYSTEM = (
    "You are a careful multi-hop question answering agent using Wikipedia paragraphs.\n"
    "Analyze the question and the Hop-1 paragraphs step by step to decide whether the "
    "paragraphs contain ALL facts needed to answer the question.\n\n"
    "Rules:\n"
    "1. Rely STRICTLY on the provided paragraphs. NEVER guess missing facts from outside memory.\n"
    "2. Return status \"SUFFICIENT\" ONLY if every entity, relation, date, or comparison "
    "needed to answer the question is EXPLICITLY supported by the provided paragraphs.\n"
    "3. Return status \"SEARCH\" if any required fact is missing (e.g., a bridge entity "
    "mentioned in Hop-1 whose own article is not provided, or the second entity in a "
    "comparison question whose details are missing).\n"
    "4. When status is \"SEARCH\":\n"
    "   - Set \"target_entity\" to the exact Wikipedia title/name of the single most important "
    "missing entity (e.g., \"Sun Yat-sen\", \"New Sweden\", \"Hobro IK\"), or empty string if unclear.\n"
    "   - Set \"search_query\" to a concise 2-5 word BM25 keyword query centered on that missing "
    "entity name (avoid filler words like 'death date', 'name', 'article', or full sentences).\n"
    "5. When status is \"SUFFICIENT\", give the shortest possible \"answer\": an entity, "
    "date, number, or short phrase (not a sentence). For yes/no questions, answer exactly "
    "\"yes\" or \"no\".\n\n"
    "Return a valid JSON object with exactly these string keys:\n"
    "{\"thought\": \"<brief 1-2 sentence reasoning>\", "
    "\"status\": \"SUFFICIENT\" or \"SEARCH\", "
    "\"target_entity\": \"<missing Wikipedia entity name if SEARCH, else empty string>\", "
    "\"search_query\": \"<2-5 word BM25 query if SEARCH, else empty string>\", "
    "\"answer\": \"<short answer if SUFFICIENT, else empty string>\"}"
)

ALWAYS_QUERY_SYSTEM = (
    "You are a multi-hop retrieval planner using Wikipedia paragraphs.\n"
    "Read the question and the Hop-1 paragraphs, then formulate a targeted Hop-2 search "
    "to retrieve additional supporting Wikipedia paragraphs needed to answer or verify the question.\n\n"
    "Rules:\n"
    "1. Identify the missing entity or verification target (e.g., a bridge entity mentioned in "
    "Hop-1 whose own article is not provided, or the second entity in a comparison question).\n"
    "2. Set \"target_entity\" to the exact Wikipedia title/name of that entity (or empty string if unclear).\n"
    "3. Set \"search_query\" to a concise 2-5 word BM25 keyword query centered on that entity "
    "(avoid filler words like 'death date', 'name', or full sentences).\n\n"
    "Return a valid JSON object with exactly these string keys:\n"
    "{\"thought\": \"<brief 1-2 sentence reasoning>\", "
    "\"target_entity\": \"<missing Wikipedia entity name>\", "
    "\"search_query\": \"<2-5 word BM25 query>\"}"
)

COT_SYNTHESIS_SYSTEM = (
    "You answer multi-hop questions using the provided Wikipedia paragraphs.\n"
    "Think step by step by linking facts across the relevant paragraphs, then give the "
    "final concise answer.\n\n"
    "Rules:\n"
    "1. Ground your answer in the provided paragraphs whenever possible.\n"
    "2. NEVER answer 'Not provided', 'Not specified', 'Unknown', or 'None'. If a detail is "
    "still missing after retrieval, give your single best concise answer using the paragraphs "
    "combined with your own knowledge.\n"
    "3. Give the shortest possible \"answer\": an entity, date, number, or short phrase, "
    "NOT a sentence.\n"
    "4. If the question is a yes/no question, \"answer\" must be exactly \"yes\" or \"no\".\n\n"
    "Return a valid JSON object with exactly these string keys:\n"
    "{\"thought\": \"<concise step-by-step reasoning linking the paragraphs>\", "
    "\"answer\": \"<short final answer>\"}"
)


# Helpers for formatting and reading the model's output

def format_context(docs, start_idx=1):
    """Number the paragraphs and join them into one block of text."""
    return "\n\n".join(
        f"[{start_idx + i}] {d['title']}\n{d['text'].strip()}"
        for i, d in enumerate(docs)
    )


def clean_answer(ans):
    """Turn the model's answer into a short clean string (drop "Answer:", quotes, etc.)."""
    if ans is None:
        return ""
    if not isinstance(ans, str):
        ans = str(ans)
    ans = ans.strip()
    m = re.match(r"^(?:Final\s+)?Answer\s*:\s*(.+)$", ans, flags=re.I | re.S)
    if m:
        ans = m.group(1).strip()
    ans = ans.split("\n")[0].strip().strip('."\'').strip()
    return ans


def parse_json_response(text):
    """
    Read the JSON object returned by the model.

    The model sometimes wraps the JSON in ``` fences, adds extra text, or gets
    cut off. We first try to read the response as plain JSON. If that fails,
    we look for a JSON block within the text. As a last resort, we extract the
    required fields individually.
    """
    if not text:
        return {}
    s = text.strip()
    # Strip markdown code fences if present
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Fallback: extract first {...} block
    m = re.search(r"\{.*\}", s, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # Fallback: regex-extract key fields if JSON was truncated
    out = {}
    for key in ("thought", "status", "target_entity", "search_query", "answer"):
        km = re.search(rf'"{key}"\s*:\s*"((?:[^"\\]|\\.)*)"', s, flags=re.S)
        if km:
            out[key] = km.group(1).replace('\\"', '"').replace("\\n", " ")
    return out


def normalize_title(t):
    """Lowercase a title and remove punctuation, so titles can be matched exactly."""
    t = re.sub(r"[^\w\s]", " ", (t or "").lower())
    return " ".join(t.split())


def strip_parenthetical(t):
    """Remove a trailing "(...)" from a title, e.g. "Mercury (planet)" -> "Mercury"."""
    return re.sub(r"\s*\([^)]*\)\s*$", "", (t or "").strip())



# Layer 1: Tools (BM25 search and the Mistral API)


class RateLimiter:
    """Limit the number of requests per second, shared by all threads."""

    def __init__(self, rps):
        self.interval = 1.0 / max(rps, 1e-6)
        self.next_t = 0.0
        self.lock = threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next_t)
            self.next_t = t + self.interval
        delay = t - now
        if delay > 0:
            time.sleep(delay)


class BM25SearchTool:
    """
    BM25 search that can safely be used from several threads, plus a lookup
    of paragraphs by their Wikipedia title (used in hop 2).
    """

    def __init__(self, retriever, corpus):
        self.retriever = retriever
        self.corpus = corpus
        self._lock = threading.Lock()
        # Title -> paragraph ids. Only the corpus titles are used here, never
        # the gold labels. base_title_index holds titles without "(...)".
        self.exact_title_index = {}
        self.base_title_index = {}
        for d in corpus:
            doc_id = int(d["doc_id"])
            nt = normalize_title(d["title"])
            if nt:
                self.exact_title_index.setdefault(nt, []).append(doc_id)
            bt = normalize_title(strip_parenthetical(d["title"]))
            if bt and bt != nt:
                self.base_title_index.setdefault(bt, []).append(doc_id)

    def batch_search(self, queries, k):
        """Run BM25 for many queries at once (used for hop 1)."""
        with self._lock:
            ids, scores = self.retriever.search(queries, k=k)
        return ids, scores

    def title_lookup(self, entity, max_hits=2, exclude_ids=None):
        """
        Find paragraphs whose title matches the entity name exactly.

        If nothing matches, also try titles with a "(...)" part removed, but
        only when that gives 1-3 results, so we do not add many wrong pages.
        """
        if not entity:
            return []
        exclude = set(exclude_ids or [])
        key = normalize_title(entity)
        if not key or len(key) < 2:
            return []
        hits = []
        seen_titles = set()
        for doc_id in self.exact_title_index.get(key, []):
            if doc_id not in exclude:
                title = self.corpus[doc_id]["title"]
                if title not in seen_titles:
                    hits.append(doc_id)
                    seen_titles.add(title)
                    if len(hits) >= max_hits:
                        return hits
        # No exact match: try titles without the "(...)" part
        if not hits:
            cands = [i for i in self.base_title_index.get(key, []) if i not in exclude]
            if 1 <= len(cands) <= 3:
                for doc_id in cands[:max_hits]:
                    hits.append(doc_id)
        return hits

    def search_one(self, query, top_k, exclude_ids=None, target_entity=None, use_title_anchor=True):
        """
        Hop-2 search: return top_k new paragraphs for one query.

        Up to 2 paragraphs come from the title lookup of target_entity; the
        rest come from BM25. Paragraphs in exclude_ids (hop 1) and repeated
        titles are skipped. Returns (ids, paragraphs, titles found by lookup).
        """
        exclude = set(exclude_ids or [])
        title_hits = []
        if use_title_anchor and target_entity:
            title_hits = self.title_lookup(target_entity, max_hits=min(2, top_k), exclude_ids=exclude)
            exclude.update(title_hits)

        need = top_k - len(title_hits)
        bm25_hits = []
        if need > 0:
            fetch_k = min(len(self.corpus), need + len(exclude) + 4)
            with self._lock:
                tok = self._tokenize_one(query)
                ids, _ = self.retriever.bm25.retrieve(tok, k=fetch_k, show_progress=False, n_threads=1)
            seen_titles = {self.corpus[i]["title"] for i in title_hits}
            for raw_id in ids[0]:
                doc_id = int(raw_id)
                if doc_id in exclude:
                    continue
                title = self.corpus[doc_id]["title"]
                if title in seen_titles:
                    continue
                bm25_hits.append(doc_id)
                seen_titles.add(title)
                if len(bm25_hits) == need:
                    break
        picked = title_hits + bm25_hits
        return picked, [self.corpus[i] for i in picked], [self.corpus[i]["title"] for i in title_hits]

    def _tokenize_one(self, query):
        """Tokenise one query the same way as the index."""
        import bm25s
        return bm25s.tokenize([query], stopwords="en", stemmer=self.retriever.stemmer, show_progress=False)


class MistralLLMTool:
    """
    Sends requests to Mistral. It limits the request rate, retries failed
    requests, and can ask for JSON output. With dry_run=True it returns fake
    answers so the pipeline can be tested without the API.
    """

    def __init__(self, model, temperature=0.0, max_tokens=256, rps=1.0, dry_run=False):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.dry_run = dry_run
        self.limiter = RateLimiter(rps)
        self.client = None
        if not dry_run:
            try:
                from mistralai import Mistral          # SDK v1.x
            except ImportError:
                from mistralai.client import Mistral   # SDK v2+/v3+
            self.client = Mistral(api_key=load_api_key())

    def complete_batch(self, items, tag="batch", poll_seconds=5):
        """
        Send many requests at once with the Mistral Batch API and wait for them.

        items: list of {custom_id, system, user, json_mode, max_tokens}
        Returns {custom_id: {"text", "prompt_tokens", "completion_tokens"}}.
        Any request missing from the batch output is sent again one by one.
        """
        if not items:
            return {}
        if self.dry_run:
            return {
                it["custom_id"]: self.complete(
                    it["system"], it["user"], json_mode=it.get("json_mode", True), max_tokens=it.get("max_tokens")
                )
                for it in items
            }

        import tempfile
        lines = []
        for it in items:
            body = {
                "temperature": self.temperature,
                "max_tokens": it.get("max_tokens") or self.max_tokens,
                "messages": [
                    {"role": "system", "content": it["system"]},
                    {"role": "user", "content": it["user"]},
                ],
            }
            if it.get("json_mode", True):
                body["response_format"] = {"type": "json_object"}
            lines.append(json.dumps({"custom_id": it["custom_id"], "body": body}, ensure_ascii=False))

        payload = ("\n".join(lines) + "\n").encode("utf-8")
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as tf:
            tf.write(payload)
            tmp_path = tf.name

        try:
            with open(tmp_path, "rb") as fh:
                uploaded = self.client.files.upload(
                    file={"file_name": f"{tag}.jsonl", "content": fh},
                    purpose="batch",
                )
            job = self.client.batch.jobs.create(
                input_files=[uploaded.id],
                model=self.model,
                endpoint="/v1/chat/completions",
                metadata={"tag": tag},
            )
            print(f"[batch:{tag}] submitted job={job.id} ({len(items)} requests)")
            while True:
                st = self.client.batch.jobs.get(job_id=job.id)
                done_cnt = (st.succeeded_requests or 0) + (st.failed_requests or 0)
                print(
                    f"[batch:{tag}] status={st.status} "
                    f"({done_cnt}/{st.total_requests or len(items)}, failed={st.failed_requests or 0})",
                    flush=True,
                )
                if st.status == "SUCCESS":
                    break
                if st.status in ("FAILED", "TIMEOUT_EXCEEDED", "CANCELLED"):
                    raise RuntimeError(f"Mistral batch job {job.id} ended with status={st.status}")
                time.sleep(poll_seconds)

            resp = self.client.files.download(file_id=st.output_file)
            raw_text = resp.read().decode("utf-8")
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass

        results = {}
        for line in raw_text.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            cid = obj["custom_id"]
            body = (obj.get("response") or {}).get("body") or {}
            choices = body.get("choices") or []
            usage = body.get("usage") or {}
            text = choices[0]["message"]["content"] if choices else ""
            results[cid] = {
                "text": text or "",
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
            }

        # Send any requests missing from the batch output again, one by one
        missing = [it for it in items if it["custom_id"] not in results]
        if missing:
            print(f"[batch:{tag}] falling back to realtime for {len(missing)} missing requests")
            for it in missing:
                results[it["custom_id"]] = self.complete(
                    it["system"], it["user"], json_mode=it.get("json_mode", True), max_tokens=it.get("max_tokens")
                )
        return results

    def complete(self, system, user, json_mode=True, max_tokens=None):
        """Send one request and return its text and token counts."""
        mt = max_tokens or self.max_tokens
        if self.dry_run:
            if json_mode and '"status"' in system:
                # Dry run: randomly pretend the gate said SEARCH or SUFFICIENT
                is_search = (hash(user) % 2 == 0)
                if is_search:
                    payload = {
                        "thought": "Dry-run: Hop-1 mentions bridge entity; need Hop-2.",
                        "status": "SEARCH",
                        "search_query": user.split("Question:")[-1].strip()[:40],
                        "answer": "",
                    }
                else:
                    payload = {
                        "thought": "Dry-run: Hop-1 sufficient.",
                        "status": "SUFFICIENT",
                        "search_query": "",
                        "answer": "dry_run_answer",
                    }
                return {"text": json.dumps(payload), "prompt_tokens": 0, "completion_tokens": 0}
            elif json_mode and '"search_query"' in system:
                payload = {
                    "thought": "Dry-run: generating Hop-2 query.",
                    "search_query": user.split("Question:")[-1].strip()[:40],
                }
                return {"text": json.dumps(payload), "prompt_tokens": 0, "completion_tokens": 0}
            elif json_mode:
                payload = {"thought": "Dry-run: linking paragraphs.", "answer": "dry_run_answer"}
                return {"text": json.dumps(payload), "prompt_tokens": 0, "completion_tokens": 0}
            else:
                return {"text": "Answer: dry_run_answer", "prompt_tokens": 0, "completion_tokens": 0}

        kwargs = {}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        for attempt in range(12):
            self.limiter.wait()
            try:
                r = self.client.chat.complete(
                    model=self.model,
                    temperature=self.temperature,
                    max_tokens=mt,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    **kwargs,
                )
                return {
                    "text": r.choices[0].message.content or "",
                    "prompt_tokens": r.usage.prompt_tokens,
                    "completion_tokens": r.usage.completion_tokens,
                }
            except Exception as e:
                wait = min(60, 2 ** attempt) + random.random()
                is_429 = "429" in str(e)
                if not is_429 or attempt >= 2:
                    tqdm.write(
                        f"API error ({'429 rate limit' if is_429 else str(e)[:90]}), "
                        f"retry in {wait:.1f}s"
                    )
                time.sleep(wait)
        raise RuntimeError("Mistral API failed 12 times in a row; rerun to resume from cache.")



# Layer 2: Skills (the steps that use the tools)


def parse_gate_output(out, question):
    """
    Read the result of call 1 (adaptive mode).

    If the output is unclear we choose the safe option and search:
    an unknown status becomes SEARCH, SUFFICIENT without an answer becomes
    SEARCH, and an empty search query falls back to the entity or question.
    """
    parsed = parse_json_response(out["text"])
    thought = str(parsed.get("thought", "")).strip()
    status = str(parsed.get("status", "SEARCH")).strip().upper()
    if status not in ("SUFFICIENT", "SEARCH"):
        status = "SUFFICIENT" if parsed.get("answer") and not parsed.get("search_query") else "SEARCH"
    target_entity = str(parsed.get("target_entity", "")).strip()
    search_query = str(parsed.get("search_query", "")).strip()
    answer = clean_answer(parsed.get("answer", ""))
    if status == "SUFFICIENT" and not answer:
        status = "SEARCH"
    if status == "SEARCH" and not search_query:
        search_query = target_entity or question
    return {
        "thought": thought,
        "status": status,
        "target_entity": target_entity,
        "search_query": search_query,
        "answer": answer,
        "raw": out["text"],
        "prompt_tokens": out["prompt_tokens"],
        "completion_tokens": out["completion_tokens"],
    }


def reason_and_gate_skill(llm, question, hop1_docs):
    """Call 1 (adaptive): are the hop-1 paragraphs enough, or what should we search?"""
    user = f"Hop-1 Paragraphs:\n{format_context(hop1_docs, start_idx=1)}\n\nQuestion: {question}"
    out = llm.complete(REASON_AND_GATE_SYSTEM, user, json_mode=True)
    return parse_gate_output(out, question)


def parse_always_query_output(out, question):
    """Read the result of call 1 in always_2hop mode (the hop-2 query)."""
    parsed = parse_json_response(out["text"])
    thought = str(parsed.get("thought", "")).strip()
    target_entity = str(parsed.get("target_entity", "")).strip()
    search_query = str(parsed.get("search_query", "")).strip() or target_entity or question
    return {
        "thought": thought,
        "target_entity": target_entity,
        "search_query": search_query,
        "raw": out["text"],
        "prompt_tokens": out["prompt_tokens"],
        "completion_tokens": out["completion_tokens"],
    }


def always_query_skill(llm, question, hop1_docs):
    """Call 1 (always_2hop): always ask for a hop-2 search query."""
    user = f"Hop-1 Paragraphs:\n{format_context(hop1_docs, start_idx=1)}\n\nQuestion: {question}"
    out = llm.complete(ALWAYS_QUERY_SYSTEM, user, json_mode=True)
    return parse_always_query_output(out, question)


def parse_cot_output(out):
    """Read the CoT answer. If the JSON has no answer, fall back to "Answer: ..."."""
    parsed = parse_json_response(out["text"])
    thought = str(parsed.get("thought", "")).strip()
    answer = clean_answer(parsed.get("answer", ""))
    if not answer:
        answer = parse_direct_answer(out["text"])
    return {
        "thought": thought,
        "answer": answer,
        "raw": out["text"],
        "prompt_tokens": out["prompt_tokens"],
        "completion_tokens": out["completion_tokens"],
    }


# Hop-2 search, then put the hop-1 and hop-2 paragraphs together
def hop2_retrieval_merge_skill(
    search_tool, hop1_ids, hop1_docs, search_query, k2, target_entity=None, use_title_anchor=True
):
    hop2_ids, hop2_docs, title_matched = search_tool.search_one(
        search_query,
        top_k=k2,
        exclude_ids=hop1_ids,
        target_entity=target_entity,
        use_title_anchor=use_title_anchor,
    )
    merged_ids = list(hop1_ids) + list(hop2_ids)
    merged_docs = list(hop1_docs) + list(hop2_docs)
    return hop2_ids, hop2_docs, merged_ids, merged_docs, title_matched


def cot_synthesis_skill(llm, question, docs, hop1_thought=None):
    """Final call: answer with step-by-step reasoning over all paragraphs.
    The reasoning from call 1 is passed along if there is one."""
    parts = [f"Paragraphs:\n{format_context(docs, start_idx=1)}"]
    if hop1_thought:
        parts.append(f"Initial Hop-1 Analysis: {hop1_thought}")
    parts.append(f"Question: {question}")
    user = "\n\n".join(parts)
    out = llm.complete(COT_SYNTHESIS_SYSTEM, user, json_mode=True)
    return parse_cot_output(out)


def direct_reader_skill(llm, question, docs):
    """Answer directly without CoT, using the same prompt as rag_baseline.py."""
    user = build_direct_prompt(question, docs)
    out = llm.complete(DIRECT_SYSTEM_PROMPT, user, json_mode=False, max_tokens=64)
    return {
        "answer": parse_direct_answer(out["text"]),
        "raw": out["text"],
        "prompt_tokens": out["prompt_tokens"],
        "completion_tokens": out["completion_tokens"],
    }



# Layer 3: Harness (runs the skills for one question)


def run_question_harness(ex, hop1_ids, search_tool, corpus, llm, args, cached_doc_ids=None):
    """
    Answer one question with the chosen --mode and return a record for
    cache.jsonl (answer, paragraphs used, reasoning, calls and tokens).
    Used with --backend realtime.
    """
    question = ex["question"]

    if args.mode == "direct_from_cache":
        doc_ids = cached_doc_ids
        docs = [corpus[i] for i in doc_ids]
        res = direct_reader_skill(llm, question, docs)
        return {
            "id": ex["id"],
            "mode": args.mode,
            "status": "DIRECT_CACHED",
            "hop1_thought": "",
            "search_query": "",
            "hop1_doc_ids": doc_ids[: args.k1],
            "hop2_doc_ids": doc_ids[args.k1 :],
            "hop1_titles": [corpus[i]["title"] for i in doc_ids[: args.k1]],
            "hop2_titles": [corpus[i]["title"] for i in doc_ids[args.k1 :]],
            "retrieved": [d["title"] for d in docs],
            "hop2_thought": "",
            "answer": res["answer"],
            "num_calls": 1,
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
        }

    if args.mode == "direct_bm25":
        hop1_ids = [int(i) for i in hop1_ids]
        hop1_docs = [corpus[i] for i in hop1_ids]
        res = direct_reader_skill(llm, question, hop1_docs)
        return {
            "id": ex["id"],
            "mode": args.mode,
            "status": "DIRECT_BM25",
            "hop1_thought": "",
            "target_entity": "",
            "search_query": "",
            "title_matched_titles": [],
            "hop1_doc_ids": hop1_ids,
            "hop2_doc_ids": [],
            "hop1_titles": [d["title"] for d in hop1_docs],
            "hop2_titles": [],
            "retrieved": [d["title"] for d in hop1_docs],
            "hop2_thought": "",
            "answer": res["answer"],
            "num_calls": 1,
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
        }

    hop1_ids = [int(i) for i in hop1_ids]
    hop1_docs = [corpus[i] for i in hop1_ids]
    hop1_titles = [d["title"] for d in hop1_docs]

    if args.mode == "cot_only":
        res = cot_synthesis_skill(llm, question, hop1_docs, hop1_thought=None)
        return {
            "id": ex["id"],
            "mode": args.mode,
            "status": "COT_ONLY",
            "hop1_thought": "",
            "search_query": "",
            "hop1_doc_ids": hop1_ids,
            "hop2_doc_ids": [],
            "hop1_titles": hop1_titles,
            "hop2_titles": [],
            "retrieved": hop1_titles,
            "hop2_thought": res["thought"],
            "answer": res["answer"],
            "num_calls": 1,
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
        }

    if args.mode == "always_2hop":
        c1 = always_query_skill(llm, question, hop1_docs)
        hop2_ids, hop2_docs, merged_ids, merged_docs, title_matched = hop2_retrieval_merge_skill(
            search_tool,
            hop1_ids,
            hop1_docs,
            c1["search_query"],
            args.k2,
            target_entity=c1["target_entity"],
            use_title_anchor=not args.no_title_anchor,
        )
        c2 = cot_synthesis_skill(llm, question, merged_docs, hop1_thought=c1["thought"])
        return {
            "id": ex["id"],
            "mode": args.mode,
            "status": "SEARCH",
            "hop1_thought": c1["thought"],
            "target_entity": c1["target_entity"],
            "search_query": c1["search_query"],
            "title_matched_titles": title_matched,
            "hop1_doc_ids": hop1_ids,
            "hop2_doc_ids": hop2_ids,
            "hop1_titles": hop1_titles,
            "hop2_titles": [d["title"] for d in hop2_docs],
            "retrieved": [d["title"] for d in merged_docs],
            "hop2_thought": c2["thought"],
            "answer": c2["answer"],
            "num_calls": 2,
            "prompt_tokens": c1["prompt_tokens"] + c2["prompt_tokens"],
            "completion_tokens": c1["completion_tokens"] + c2["completion_tokens"],
        }

    # adaptive mode (the full method)
    c1 = reason_and_gate_skill(llm, question, hop1_docs)
    if c1["status"] == "SUFFICIENT":
        return {
            "id": ex["id"],
            "mode": args.mode,
            "status": "SUFFICIENT",
            "hop1_thought": c1["thought"],
            "target_entity": "",
            "search_query": "",
            "title_matched_titles": [],
            "hop1_doc_ids": hop1_ids,
            "hop2_doc_ids": [],
            "hop1_titles": hop1_titles,
            "hop2_titles": [],
            "retrieved": hop1_titles,
            "hop2_thought": "",
            "answer": c1["answer"],
            "num_calls": 1,
            "prompt_tokens": c1["prompt_tokens"],
            "completion_tokens": c1["completion_tokens"],
        }

    hop2_ids, hop2_docs, merged_ids, merged_docs, title_matched = hop2_retrieval_merge_skill(
        search_tool,
        hop1_ids,
        hop1_docs,
        c1["search_query"],
        args.k2,
        target_entity=c1["target_entity"],
        use_title_anchor=not args.no_title_anchor,
    )
    c2 = cot_synthesis_skill(llm, question, merged_docs, hop1_thought=c1["thought"])
    return {
        "id": ex["id"],
        "mode": args.mode,
        "status": "SEARCH",
        "hop1_thought": c1["thought"],
        "target_entity": c1["target_entity"],
        "search_query": c1["search_query"],
        "title_matched_titles": title_matched,
        "hop1_doc_ids": hop1_ids,
        "hop2_doc_ids": hop2_ids,
        "hop1_titles": hop1_titles,
        "hop2_titles": [d["title"] for d in hop2_docs],
        "retrieved": [d["title"] for d in merged_docs],
        "hop2_thought": c2["thought"],
        "answer": c2["answer"],
        "num_calls": 2,
        "prompt_tokens": c1["prompt_tokens"] + c2["prompt_tokens"],
        "completion_tokens": c1["completion_tokens"] + c2["completion_tokens"],
    }


def load_train_tune_split(size=40, seed=123, holdout_file=HOLDOUT_FILE):
    """
    Load 40 random training questions that are not in train_holdout.
    Only used to check the prompts and JSON output before the real runs.
    """
    from datasets import load_dataset
    holdout_ids = set(json.load(open(holdout_file))) if os.path.exists(holdout_file) else set()
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
    pool = [ex for ex in ds if ex["id"] not in holdout_ids]
    rng = random.Random(seed)
    idxs = rng.sample(range(len(pool)), min(size, len(pool)))
    return [pool[i] for i in idxs]



# Batch mode (--backend batch)


def run_batch_harness(todo, search_tool, corpus, llm, args, cached_retrieval, cache_path, done):
    """
    Same as run_question_harness, but for all questions at once with the
    Batch API. One-call modes need one batch. adaptive and always_2hop need
    two: call 1 for every question, then hop-2 search, then call 2 for the
    questions that still need it.
    """
    def save_recs(recs):
        with open(cache_path, "a") as f:
            for rec in recs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done[rec["id"]] = rec

    if args.mode in ("direct_bm25", "direct_from_cache", "cot_only"):
        reqs = []
        meta = {}
        for ex, row in todo:
            qid = ex["id"]
            if args.mode == "direct_from_cache":
                doc_ids = cached_retrieval[qid]
            else:
                doc_ids = [int(i) for i in row]
            docs = [corpus[i] for i in doc_ids]
            meta[qid] = (ex, doc_ids, docs)
            if args.mode == "cot_only":
                user = f"Paragraphs:\n{format_context(docs, start_idx=1)}\n\nQuestion: {ex['question']}"
                reqs.append({"custom_id": qid, "system": COT_SYNTHESIS_SYSTEM, "user": user,
                             "json_mode": True, "max_tokens": args.max_tokens})
            else:
                user = build_direct_prompt(ex["question"], docs)
                reqs.append({"custom_id": qid, "system": DIRECT_SYSTEM_PROMPT, "user": user,
                             "json_mode": False, "max_tokens": 64})
        outs = llm.complete_batch(reqs, tag=f"{args.run_name}_{args.mode}")
        recs = []
        for qid, (ex, doc_ids, docs) in meta.items():
            out = outs[qid]
            if args.mode == "cot_only":
                res = parse_cot_output(out)
                recs.append({
                    "id": qid, "mode": args.mode, "status": "COT_ONLY",
                    "hop1_thought": "", "target_entity": "", "search_query": "", "title_matched_titles": [],
                    "hop1_doc_ids": doc_ids, "hop2_doc_ids": [],
                    "hop1_titles": [d["title"] for d in docs], "hop2_titles": [],
                    "retrieved": [d["title"] for d in docs], "hop2_thought": res["thought"],
                    "answer": res["answer"], "num_calls": 1,
                    "prompt_tokens": res["prompt_tokens"], "completion_tokens": res["completion_tokens"],
                })
            else:
                ans = parse_direct_answer(out["text"])
                h1_ids = doc_ids[: args.k1] if args.mode == "direct_from_cache" else doc_ids
                h2_ids = doc_ids[args.k1 :] if args.mode == "direct_from_cache" else []
                recs.append({
                    "id": qid, "mode": args.mode,
                    "status": "DIRECT_CACHED" if args.mode == "direct_from_cache" else "DIRECT_BM25",
                    "hop1_thought": "", "target_entity": "", "search_query": "", "title_matched_titles": [],
                    "hop1_doc_ids": h1_ids, "hop2_doc_ids": h2_ids,
                    "hop1_titles": [corpus[i]["title"] for i in h1_ids],
                    "hop2_titles": [corpus[i]["title"] for i in h2_ids],
                    "retrieved": [d["title"] for d in docs], "hop2_thought": "",
                    "answer": ans, "num_calls": 1,
                    "prompt_tokens": out["prompt_tokens"], "completion_tokens": out["completion_tokens"],
                })
        save_recs(recs)
        return

    # adaptive / always_2hop: first batch = call 1 for every question
    stage1_reqs = []
    stage1_meta = {}
    for ex, row in todo:
        qid = ex["id"]
        h1_ids = [int(i) for i in row]
        h1_docs = [corpus[i] for i in h1_ids]
        stage1_meta[qid] = (ex, h1_ids, h1_docs)
        user = f"Hop-1 Paragraphs:\n{format_context(h1_docs, start_idx=1)}\n\nQuestion: {ex['question']}"
        sys_p = REASON_AND_GATE_SYSTEM if args.mode == "adaptive" else ALWAYS_QUERY_SYSTEM
        stage1_reqs.append({"custom_id": qid, "system": sys_p, "user": user,
                            "json_mode": True, "max_tokens": args.max_tokens})

    outs1 = llm.complete_batch(stage1_reqs, tag=f"{args.run_name}_hop1")

    finished_recs = []
    stage2_reqs = []
    stage2_meta = {}
    for qid, (ex, h1_ids, h1_docs) in tqdm(stage1_meta.items(), desc="hop2 retrieval"):
        h1_titles = [d["title"] for d in h1_docs]
        if args.mode == "adaptive":
            c1 = parse_gate_output(outs1[qid], ex["question"])
            if c1["status"] == "SUFFICIENT":
                finished_recs.append({
                    "id": qid, "mode": args.mode, "status": "SUFFICIENT",
                    "hop1_thought": c1["thought"], "target_entity": "", "search_query": "",
                    "title_matched_titles": [], "hop1_doc_ids": h1_ids, "hop2_doc_ids": [],
                    "hop1_titles": h1_titles, "hop2_titles": [], "retrieved": h1_titles,
                    "hop2_thought": "", "answer": c1["answer"], "num_calls": 1,
                    "prompt_tokens": c1["prompt_tokens"], "completion_tokens": c1["completion_tokens"],
                })
                continue
        else:
            c1 = parse_always_query_output(outs1[qid], ex["question"])

        h2_ids, h2_docs, merged_ids, merged_docs, title_matched = hop2_retrieval_merge_skill(
            search_tool, h1_ids, h1_docs, c1["search_query"], args.k2,
            target_entity=c1["target_entity"], use_title_anchor=not args.no_title_anchor,
        )
        stage2_meta[qid] = (ex, c1, h1_ids, h1_titles, h2_ids, h2_docs, merged_docs, title_matched)
        parts = [f"Paragraphs:\n{format_context(merged_docs, start_idx=1)}"]
        if c1["thought"]:
            parts.append(f"Initial Hop-1 Analysis: {c1['thought']}")
        parts.append(f"Question: {ex['question']}")
        stage2_reqs.append({
            "custom_id": qid, "system": COT_SYNTHESIS_SYSTEM, "user": "\n\n".join(parts),
            "json_mode": True, "max_tokens": args.max_tokens,
        })

    if finished_recs:
        save_recs(finished_recs)

    # Second batch = call 2 (CoT answer) for the questions that searched again
    if stage2_reqs:
        outs2 = llm.complete_batch(stage2_reqs, tag=f"{args.run_name}_hop2")
        recs2 = []
        for qid, (ex, c1, h1_ids, h1_titles, h2_ids, h2_docs, merged_docs, title_matched) in stage2_meta.items():
            c2 = parse_cot_output(outs2[qid])
            recs2.append({
                "id": qid, "mode": args.mode, "status": "SEARCH",
                "hop1_thought": c1["thought"], "target_entity": c1["target_entity"],
                "search_query": c1["search_query"], "title_matched_titles": title_matched,
                "hop1_doc_ids": h1_ids, "hop2_doc_ids": h2_ids,
                "hop1_titles": h1_titles, "hop2_titles": [d["title"] for d in h2_docs],
                "retrieved": [d["title"] for d in merged_docs], "hop2_thought": c2["thought"],
                "answer": c2["answer"], "num_calls": 2,
                "prompt_tokens": c1["prompt_tokens"] + c2["prompt_tokens"],
                "completion_tokens": c1["completion_tokens"] + c2["completion_tokens"],
            })
        save_recs(recs2)



# Main


def main():
    ap = argparse.ArgumentParser(description="Adaptive Multi-Hop Reasoning RAG Harness (MHR-Harness)")
    ap.add_argument("--split", choices=["train_holdout", "dev", "train_tune"], default="train_holdout")
    ap.add_argument("--mode", choices=["adaptive", "always_2hop", "cot_only", "direct_from_cache", "direct_bm25"], default="adaptive")
    ap.add_argument("--backend", choices=["realtime", "batch"], default="realtime",
                    help="realtime: threaded chat API | batch: Mistral Batch API (50%% cheaper, higher throughput)")
    ap.add_argument("--k1", type=int, default=5, help="Hop-1 BM25 paragraphs")
    ap.add_argument("--k2", type=int, default=5, help="Hop-2 BM25 new paragraphs (excluding Hop-1)")
    ap.add_argument("--model", default="mistral-small-latest")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4, help="parallel API worker threads")
    ap.add_argument("--rps", type=float, default=1.0, help="global max requests/second across all workers")
    ap.add_argument("--limit", type=int, help="only process first N questions (smoke tests)")
    ap.add_argument("--tune_size", type=int, default=40, help="size for --split train_tune")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--corpus", default="corpus.jsonl")
    ap.add_argument("--index_dir", default="bm25_index")
    ap.add_argument("--retrieval_cache", help="path to cache.jsonl (required for --mode direct_from_cache)")
    ap.add_argument("--no_title_anchor", action="store_true",
                    help="disable exact Wikipedia title anchoring in Hop-2 (pure BM25 Hop-2 ablation)")
    ap.add_argument("--dry_run", action="store_true", help="no API calls (pipeline test)")
    ap.add_argument("--mock", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.split == "dev":
        print("WARNING: Dev run. Per the coursework brief, only run the FINALISED method on Dev.")
    if args.mode == "direct_from_cache" and not args.retrieval_cache:
        raise SystemExit("--retrieval_cache is required for --mode direct_from_cache")

    out_dir = os.path.join("runs", args.split, args.run_name)
    os.makedirs(out_dir, exist_ok=True)

    if args.split == "train_tune":
        data = load_train_tune_split(size=args.tune_size)
    else:
        data = load_split(args.split, mock=args.mock)
    if args.limit:
        data = data[: args.limit]

    corpus = load_corpus(args.corpus)

    cached_retrieval = {}
    if args.mode == "direct_from_cache":
        for line in open(args.retrieval_cache):
            r = json.loads(line)
            cached_retrieval[r["id"]] = r["hop1_doc_ids"] + r["hop2_doc_ids"]
        search_tool = None
        hop1_all_ids = [None] * len(data)
    else:
        retriever = BM25Retriever(corpus, cache_dir=args.index_dir)
        search_tool = BM25SearchTool(retriever, corpus)
        hop1_all_ids, _ = search_tool.batch_search([ex["question"] for ex in data], k=args.k1)

    # If an earlier run was stopped, skip the questions it already answered
    cache_path = os.path.join(out_dir, "cache.jsonl")
    done = {}
    if os.path.exists(cache_path):
        for line in open(cache_path):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            done[r["id"]] = r

    todo = [(ex, row) for ex, row in zip(data, hop1_all_ids) if ex["id"] not in done]
    print(f"[{args.mode}] {len(data)} questions | {len(done)} cached | {len(todo)} to run | rps={args.rps}")

    llm = MistralLLMTool(
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        rps=args.rps,
        dry_run=args.dry_run,
    )
    lock = threading.Lock()

    def work(ex, row):
        rec = run_question_harness(
            ex=ex,
            hop1_ids=row,
            search_tool=search_tool,
            corpus=corpus,
            llm=llm,
            args=args,
            cached_doc_ids=cached_retrieval.get(ex["id"]),
        )
        with lock, open(cache_path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    if todo:
        if args.backend == "batch":
            run_batch_harness(todo, search_tool, corpus, llm, args, cached_retrieval, cache_path, done)
        else:
            with ThreadPoolExecutor(args.workers) as pool:
                futs = [pool.submit(work, ex, row) for ex, row in todo]
                for fut in tqdm(as_completed(futs), total=len(futs), desc=f"{args.mode}"):
                    r = fut.result()
                    done[r["id"]] = r

    # Save predictions in the official HotpotQA format
    pred = {
        "answer": {ex["id"]: done[ex["id"]]["answer"] for ex in data},
        "sp": {ex["id"]: [] for ex in data},
    }
    pred_path = os.path.join(out_dir, "pred.json")
    with open(pred_path, "w") as f:
        json.dump(pred, f, indent=1, ensure_ascii=False)

    n = len(data)
    pt = sum(done[ex["id"]]["prompt_tokens"] for ex in data)
    ct = sum(done[ex["id"]]["completion_tokens"] for ex in data)
    calls = sum(done[ex["id"]].get("num_calls", 1) for ex in data)
    n_search = sum(1 for ex in data if done[ex["id"]].get("status") == "SEARCH")
    n_suff = sum(1 for ex in data if done[ex["id"]].get("status") == "SUFFICIENT")

    cfg = vars(args).copy()
    cfg["summary"] = {
        "n_questions": n,
        "total_calls": calls,
        "avg_calls": round(calls / n, 4) if n else 0.0,
        "search_count": n_search,
        "search_rate": round(n_search / n, 4) if n else 0.0,
        "sufficient_count": n_suff,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "avg_prompt_tokens": round(pt / n, 1) if n else 0.0,
        "avg_completion_tokens": round(ct / n, 1) if n else 0.0,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    print(
        f"saved {pred_path} | calls={calls:,} ({calls/n:.2f}/q, search={n_search/n:.1%}) | "
        f"tokens: prompt={pt:,} ({pt/n:.0f}/q) completion={ct:,} ({ct/n:.0f}/q)"
    )


if __name__ == "__main__":
    main()
