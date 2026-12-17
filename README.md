# NLP Coursework — Group 17: `MHR-Harness`

Multi-hop question answering using **HotpotQA** and `mistral-small-latest` (`temperature=0.0`). The system retrieves relevant information from a combined corpus of 509,315 Wikipedia paragraphs from HotpotQA.

**Method in brief:** First, BM25 retrieves the 5 most relevant paragraphs. The LLM then checks whether they contain enough information to answer the question. If not, it searches again for the missing entity using a title lookup and BM25. Finally, the LLM uses all the retrieved paragraphs to generate an answer with Chain-of-Thought (CoT) reasoning.

**Final result on HotpotQA Dev (N = 7,405, official script):** EM **54.03** / F1 **67.88**, vs. 43.44 / 55.07 for the BM25 baseline.

**Dev predictions for submission:** `runs/dev/mhr_adaptive/pred.json`

**Relation to the lab sheets:** We followed the Mistral API approach from Week 7 and the RAG pipeline from Weeks 9–10, which retrieves relevant information, builds context and generates an answer. Instead of using the labs' embedding and FAISS-based retrieval, we implemented BM25 to search the full corpus. We also added our own sufficiency check, second-hop retrieval and Chain-of-Thought (CoT) answering.

---

## 1. Setup

Python 3.12 (experiments were run on macOS, Python 3.12.13).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set your Mistral API key:

```bash
export MISTRAL_API_KEY="your_mistral_api_key"
```

or save it in a `.env` file (without `export`):

```bash
echo 'MISTRAL_API_KEY=your_mistral_api_key' > .env
```

Run the unit tests (no API key needed):

```bash
python -m unittest discover -s tests -v
```

---

## 2. Running the Experiments

### Step 1 — Build the corpus

Downloads HotpotQA and creates a collection of unique paragraphs, removing duplicates. It uses only the paragraphs, not the questions, answers or supporting-fact labels. The BM25 index is created and saved in `bm25_index/` the first time it runs.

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

All saved runs are included in `runs/`, so this step can be run **without an API key** to check the reported numbers (Steps 3–4 are only needed to regenerate the runs).

```bash
# Create gold_dev.json and per-type scores
python evaluate.py --pred runs/dev/mhr_adaptive/pred.json --split dev

# Official HotpotQA script (unmodified)
python hotpot_evaluate_v1.py runs/dev/mhr_adaptive/pred.json gold_dev.json
python hotpot_evaluate_v1.py runs/dev/bm25_k5/pred.json gold_dev.json

# Accuracy by number of gold paragraphs retrieved (0/2, 1/2, 2/2)
python analyze_by_retrieval.py --run runs/train_holdout/bm25_k5 --split train_holdout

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
