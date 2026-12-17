# 6CCSANLP Coursework — Group 17: `MHR-Harness`

Multi-hop open-domain QA on **HotpotQA** with `mistral-small-latest` (`temperature=0.0`), retrieving from a pooled corpus of 509,315 HotpotQA Wikipedia paragraphs.

**Method in brief:** retrieve 5 paragraphs with BM25 → the LLM decides whether the evidence is sufficient → if not, it runs a second retrieval for the missing entity (title lookup + BM25) → it answers with Chain-of-Thought over all paragraphs. See the report for details.

**Final result on HotpotQA Dev (N = 7,405, official script):** EM **54.03** / F1 **67.88**, vs. 43.44 / 55.07 for the BM25 baseline.

**Dev predictions for submission:** `runs/dev/mhr_adaptive/pred.json`

**Relation to the lab sheets:** we started from the Week 7 Mistral API call pattern and the Week 9–10 RAG pipeline (retrieve → build context → generate). We replaced the labs' embedding + FAISS retrieval with BM25 over the full corpus, and added our own sufficiency gate, second-hop retrieval and CoT answering.

---

## 1. Setup

Python 3.12 (experiments were run on macOS, Python 3.12.13).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set your Mistral API key (or put the same line in a `.env` file):

```bash
export MISTRAL_API_KEY="your_mistral_api_key"
```

Run the unit tests (no API key needed):

```bash
python -m unittest discover -s tests -v
```

---

## 2. Running the Experiments

### Step 1 — Build the corpus

Downloads HotpotQA and builds a deduplicated paragraph corpus (paragraphs only; no questions, answers or labels). The BM25 index is built and cached in `bm25_index/` on first use.

```bash
python build_corpus.py --out corpus.jsonl

# Optional: BM25 recall at different k
python bm25_retrieve.py --corpus corpus.jsonl --split train_holdout --k 5 10 20 50 100
```

### Step 2 — Data splits

- `train_holdout` (2,000 training questions, IDs in `train_holdout_ids.json`): used for all baselines, ablations and design decisions.
- `dev` (7,405 questions): used **only once**, for the final evaluation.

### Step 3 — Baselines and ablations on `train_holdout`

```bash
# Baselines
python rag_baseline.py --split train_holdout --mode closed_book --run_name closed_book
python rag_baseline.py --split train_holdout --mode rag --k 5 --run_name bm25_k5
python rag_baseline.py --split train_holdout --mode oracle --run_name oracle

# BM25 with k=10
python multihop_rag.py --split train_holdout --mode direct_bm25 --k1 10 --backend batch --run_name bm25_k10

# CoT only (no second hop)
python multihop_rag.py --split train_holdout --mode cot_only --k1 5 --backend batch --run_name bm25_k5_cot

# No title lookup in the second hop
python multihop_rag.py --split train_holdout --mode adaptive --no_title_anchor --k1 5 --k2 5 --backend batch --run_name mhr_adaptive_notitle

# No sufficiency gate (always two hops)
python multihop_rag.py --split train_holdout --mode always_2hop --k1 5 --k2 5 --backend batch --run_name mhr_always_2hop

# Full MHR-Harness
python multihop_rag.py --split train_holdout --mode adaptive --k1 5 --k2 5 --backend batch --run_name mhr_adaptive

# No CoT (direct answer from the same retrieved paragraphs)
python multihop_rag.py --split train_holdout --mode direct_from_cache \
    --retrieval_cache runs/train_holdout/mhr_adaptive/cache.jsonl \
    --k1 5 --k2 5 --backend batch --run_name mhr_direct_reader
```

### Step 4 — Final evaluation on `dev`

```bash
# Baseline
python multihop_rag.py --split dev --mode direct_bm25 --k1 5 --backend batch --run_name bm25_k5

# MHR-Harness (produces the submitted predictions)
python multihop_rag.py --split dev --mode adaptive --k1 5 --k2 5 --backend batch --run_name mhr_adaptive
```

### Step 5 — Scoring, analysis and figures

```bash
# Create gold_dev.json and per-type scores
python evaluate.py --pred runs/dev/mhr_adaptive/pred.json --split dev

# Official HotpotQA script (unmodified)
python hotpot_evaluate_v1.py runs/dev/mhr_adaptive/pred.json gold_dev.json
python hotpot_evaluate_v1.py runs/dev/bm25_k5/pred.json gold_dev.json

# Error analysis, significance tests and case studies
python analyze_multihop.py --run runs/dev/mhr_adaptive --baseline runs/dev/bm25_k5 --split dev --cases 3

# Figures used in the report
python generate_figures.py --out_dir figures
```

All runs save `pred.json`, `config.json` and a resumable `cache.jsonl` under `runs/<split>/<run_name>/`. `--backend realtime` can be used instead of `--backend batch`.

---

## 3. Files

| File / folder | Contents |
|---|---|
| `build_corpus.py` | Builds the paragraph corpus |
| `common.py` | Shared data loading, BM25 retriever, API key loading |
| `bm25_retrieve.py` | BM25 retrieval evaluation |
| `rag_baseline.py` | Baselines (closed-book, BM25 RAG, oracle) |
| `multihop_rag.py` | MHR-Harness and its ablations |
| `evaluate.py` | EM/F1 with per-type breakdowns |
| `hotpot_evaluate_v1.py` | Official HotpotQA evaluation script (unmodified) |
| `analyze_by_retrieval.py`, `analyze_multihop.py` | Analysis scripts |
| `generate_figures.py` | Generates the report figures |
| `tests/` | Unit tests |
| `runs/` | Saved predictions and LLM caches for every run |
| `results/` | Saved evaluation and analysis outputs |
| `figures/` | Report figures |
