"""
Adaptive Multi-Hop Reasoning RAG Harness (MHR-Harness) for HotpotQA.

Extends the single-hop BM25 baseline (rag_baseline.py) using the Week 9/10
Tools -> Skills -> Harness architecture on the pooled 509k-paragraph HotpotQA
corpus and Mistral JSON mode.

Modes (--mode):
    adaptive          : Full MHR-Harness. Hop-1 BM25 -> Reason & Sufficiency Gate
                        -> stop in 1 call if SUFFICIENT, else targeted Hop-2 BM25
                        (excluding Hop-1 doc_ids) -> CoT synthesis (Call 2).
    always_2hop       : Ablation (no sufficiency gate). Always generates a Hop-2
                        query, retrieves Hop-2 paragraphs, and runs CoT synthesis.
    cot_only          : Ablation (Week 10 CoT only, no Hop-2 retrieval). Single-hop
                        BM25 top-k -> CoT JSON synthesis (1 call).
    direct_from_cache : Ablation (2-hop evidence + direct non-CoT reader). Reuses
                        the exact retrieved doc_ids from a previous 2-hop cache
                        (--retrieval_cache) and runs rag_baseline's direct prompt.

Usage:
    export MISTRAL_API_KEY=...
    # Dry run (no API calls)
    python multihop_rag.py --mode adaptive --limit 20 --dry_run --run_name dry_test
    # Development / ablations on fixed train_holdout (2,000 questions)
    python multihop_rag.py --split train_holdout --mode adaptive --k1 5 --k2 5 --run_name mhr_adaptive
    # Final evaluation on Dev (run ONCE after method is frozen)
    python multihop_rag.py --split dev --mode adaptive --k1 5 --k2 5 --run_name mhr_adaptive

Outputs (in runs/<split>/<run_name>/):
    pred.json     Official HotpotQA format {"answer": {id: ans}, "sp": {id: []}}
    cache.jsonl   One JSON record per question (resumable; reruns skip finished ids)
    config.json   All hyperparameters + summary call/token statistics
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

from common import BM25Retriever, HOLDOUT_FILE, load_corpus, load_split
from rag_baseline import SYSTEM_PROMPT as DIRECT_SYSTEM_PROMPT, build_prompt as build_direct_prompt, parse_answer as parse_direct_answer

# ---------------------------------------------------------------------------
# Prompts (Tools/Skills layer)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Helpers: formatting & parsing
# ---------------------------------------------------------------------------

def format_context(docs, start_idx=1):
    return "\n\n".join(
        f"[{start_idx + i}] {d['title']}\n{d['text'].strip()}"
        for i, d in enumerate(docs)
    )


def clean_answer(ans):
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
    """Parse JSON from Mistral JSON mode with defensive fence/substring fallback."""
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
    """Canonical key for exact Wikipedia title lookup (pure document metadata)."""
    t = re.sub(r"[^\w\s]", " ", (t or "").lower())
    return " ".join(t.split())


def strip_parenthetical(t):
    return re.sub(r"\s*\([^)]*\)\s*$", "", (t or "").strip())


# ---------------------------------------------------------------------------
# Layer 1: Tools (BM25 Search Tool + Rate-Limited Mistral LLM Tool)
# ---------------------------------------------------------------------------

class RateLimiter:
    """Global (all threads) cap on requests per second."""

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
    """Thread-safe wrapper around common.BM25Retriever with optional exact-title anchoring."""

    def __init__(self, retriever, corpus):
        self.retriever = retriever
        self.corpus = corpus
        self._lock = threading.Lock()
        # Build lightweight title lookup over corpus metadata (titles only, no labels)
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
        with self._lock:
            ids, scores = self.retriever.search(queries, k=k)
        return ids, scores

    def title_lookup(self, entity, max_hits=2, exclude_ids=None):
        """Exact normalized Wikipedia title match (plus unambiguous parenthetical fallback)."""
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
        # If no exact title hit, check parenthetical disambiguation (e.g. 'Drake' -> 'Drake (musician)')
        if not hits:
            cands = [i for i in self.base_title_index.get(key, []) if i not in exclude]
            if 1 <= len(cands) <= 3:
                for doc_id in cands[:max_hits]:
                    hits.append(doc_id)
        return hits

    def search_one(self, query, top_k, exclude_ids=None, target_entity=None, use_title_anchor=True):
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
                # Avoid wasting slots on duplicate-title paragraphs when alternatives exist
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
        import bm25s
        return bm25s.tokenize([query], stopwords="en", stemmer=self.retriever.stemmer, show_progress=False)


class MistralLLMTool:
    """Rate-limited, retrying Mistral chat completion tool with JSON mode support."""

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
            api_key = os.environ.get("MISTRAL_API_KEY")
            if not api_key and os.path.exists(".env"):
                for line in open(".env"):
                    line = line.strip()
                    if line.startswith("MISTRAL_API_KEY="):
                        api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                        break
            if not api_key:
                raise SystemExit("MISTRAL_API_KEY environment variable (or .env entry) is not set.")
            self.client = Mistral(api_key=api_key)

    def complete_batch(self, items, tag="batch", poll_seconds=5):
        """Submit a list of {custom_id, system, user, json_mode, max_tokens} via Mistral Batch API.
        Returns dict[custom_id] -> {'text', 'prompt_tokens', 'completion_tokens'}.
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

        # Realtime fallback for any individual failed/missing request in the batch
        missing = [it for it in items if it["custom_id"] not in results]
        if missing:
            print(f"[batch:{tag}] falling back to realtime for {len(missing)} missing requests")
            for it in missing:
                results[it["custom_id"]] = self.complete(
                    it["system"], it["user"], json_mode=it.get("json_mode", True), max_tokens=it.get("max_tokens")
                )
        return results

    def complete(self, system, user, json_mode=True, max_tokens=None):
        mt = max_tokens or self.max_tokens
        if self.dry_run:
            if json_mode and '"status"' in system:
                # Deterministic dry-run: alternate SUFFICIENT / SEARCH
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


# ---------------------------------------------------------------------------
# Layer 2: Skills (Retrieval, Reason-and-Gate, Always-Query, Synthesis, Direct)
# ---------------------------------------------------------------------------

def parse_gate_output(out, question):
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
    user = f"Hop-1 Paragraphs:\n{format_context(hop1_docs, start_idx=1)}\n\nQuestion: {question}"
    out = llm.complete(REASON_AND_GATE_SYSTEM, user, json_mode=True)
    return parse_gate_output(out, question)


def parse_always_query_output(out, question):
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
    user = f"Hop-1 Paragraphs:\n{format_context(hop1_docs, start_idx=1)}\n\nQuestion: {question}"
    out = llm.complete(ALWAYS_QUERY_SYSTEM, user, json_mode=True)
    return parse_always_query_output(out, question)


def parse_cot_output(out):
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
    parts = [f"Paragraphs:\n{format_context(docs, start_idx=1)}"]
    if hop1_thought:
        parts.append(f"Initial Hop-1 Analysis: {hop1_thought}")
    parts.append(f"Question: {question}")
    user = "\n\n".join(parts)
    out = llm.complete(COT_SYNTHESIS_SYSTEM, user, json_mode=True)
    return parse_cot_output(out)


def direct_reader_skill(llm, question, docs):
    user = build_direct_prompt(question, docs)
    out = llm.complete(DIRECT_SYSTEM_PROMPT, user, json_mode=False, max_tokens=64)
    return {
        "answer": parse_direct_answer(out["text"]),
        "raw": out["text"],
        "prompt_tokens": out["prompt_tokens"],
        "completion_tokens": out["completion_tokens"],
    }


# ---------------------------------------------------------------------------
# Layer 3: Harness Orchestration
# ---------------------------------------------------------------------------

def run_question_harness(ex, hop1_ids, search_tool, corpus, llm, args, cached_doc_ids=None):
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

    # Default: adaptive (Full MHR-Harness)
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
    """Load a tiny slice of TRAIN strictly disjoint from train_holdout (for prompt sanity checks)."""
    from datasets import load_dataset
    holdout_ids = set(json.load(open(holdout_file))) if os.path.exists(holdout_file) else set()
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
    pool = [ex for ex in ds if ex["id"] not in holdout_ids]
    rng = random.Random(seed)
    idxs = rng.sample(range(len(pool)), min(size, len(pool)))
    return [pool[i] for i in idxs]


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def run_batch_harness(todo, search_tool, corpus, llm, args, cached_retrieval, cache_path, done):
    """Execute all pending questions in 1 or 2 synchronized Mistral Batch API waves."""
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

    # Two-wave batch for adaptive / always_2hop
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


def main():
    ap = argparse.ArgumentParser(description="Adaptive Multi-Hop Reasoning RAG Harness (MHR-Harness)")
    ap.add_argument("--split", choices=["train_holdout", "dev", "train_tune"], default="train_holdout")
    ap.add_argument("--mode", choices=["adaptive", "always_2hop", "cot_only", "direct_from_cache", "direct_bm25"], default="adaptive")
    ap.add_argument("--backend", choices=["realtime", "batch"], default="realtime",
                    help="realtime: threaded chat API | batch: Mistral Batch API (50% cheaper, higher throughput)")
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

    # Resume support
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

    # Save official HotpotQA prediction file
    pred = {
        "answer": {ex["id"]: done[ex["id"]]["answer"] for ex in data},
        "sp": {ex["id"]: [] for ex in data},
    }
    pred_path = os.path.join(out_dir, "pred.json")
    with open(pred_path, "w") as f:
        json.dump(pred, f, indent=1, ensure_ascii=False)

    # Aggregate statistics for reproducibility & budget reporting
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
