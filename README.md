# 6CCSANLP Coursework — Group 17: Adaptive Multi-Hop Reasoning RAG Harness (`MHR-Harness`)

Open-domain multi-hop Question Answering on **HotpotQA** using a **pooled HotpotQA retrieval corpus** (509,315 unique Wikipedia paragraphs) and `mistral-small-latest` (`temperature=0.0`).

Built around the module's **Tools → Skills → Harness** architecture (Weeks 9–10), **`MHR-Harness`** directly targets the empirical single-hop retrieval bottleneck observed in our baseline analysis (where 50.8% of `train_holdout` questions — and 53.0% of bridge questions — retrieve only 1/2 gold paragraphs, collapsing bridge EM from `0.8022` to `0.3960`):

1. **Hop-1 Retrieval (`BM25SearchTool`):** Retrieve top-$k_1=5$ paragraphs over the pooled 509,315-paragraph corpus.
2. **Reason & Evidence-Sufficiency Gate (`reason_and_gate_skill`, Call 1, Mistral JSON mode):** Reasons step-by-step strictly over Hop-1 evidence:
   - If **`SUFFICIENT`** → emits a concise answer and **terminates in 1 LLM call** (avoiding both unnecessary API cost and distractor drift).
   - If **`SEARCH`** → identifies the missing bridge entity (or second compared entity) as `target_entity` plus a concise 2–5 word `search_query`.
3. **Entity-Title-Anchored Hop-2 Retrieval (`hop2_retrieval_merge_skill`):** Combines exact normalized Wikipedia title anchoring (using corpus title metadata only; no labels) with BM25 search over `search_query` while excluding Hop-1 `doc_id`s, retrieving $k_2=5$ genuinely new paragraphs.
4. **Reasoning-Grounded Synthesis (`cot_synthesis_skill`, Call 2, Mistral JSON mode):** Explicit multi-hop Chain-of-Thought linking Hop-1 + Hop-2 paragraphs to produce a concise HotpotQA answer without abstention.

### Relation to the Module Lab Sheets

Our implementation starts from the patterns introduced in the module labs and extends them:

- **Week 7 (Prompting with Mistral):** the basic `Mistral` client + `client.chat.complete(model="mistral-small-latest", messages=[...])` call pattern, which we extend with system prompts, `temperature=0.0`, retry/back-off on rate limits, `cache.jsonl` resumability, and optional Mistral Batch API support.
- **Weeks 9–10 (RAG / Reasoning with RAG):** the retrieve → concatenate context → generate pipeline. The labs use `mistral-embed` + FAISS over a toy 4-document knowledge base; we instead use sparse BM25 (`bm25s`) over the full 509,315-paragraph pooled HotpotQA corpus, and add our own Reason-and-Gate sufficiency check, Entity-Title-Anchored Hop-2 retrieval, and CoT synthesis on top.

The code itself is written as standalone, command-line scripts (`common.py`, `rag_baseline.py`, `multihop_rag.py`) rather than copied from the lab notebooks.

---

## 1. Environment Setup

Python 3.12 is recommended. The original experiments were run on macOS Apple Silicon with Python 3.12.13.

### Option A: `uv` (recommended)
```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### Option B: standard `venv` + `pip`
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Mistral API Key
Export your Mistral API key (or save it in a local `.env` file, which is gitignored):
```bash
export MISTRAL_API_KEY="your_mistral_api_key"
# or: echo 'MISTRAL_API_KEY=your_mistral_api_key' > .env
```

---
### Running Tests

Run the unit tests from the repository root:

```bash
python -m unittest discover -s tests -v
```

The tests cover answer parsing, JSON response handling, title normalisation and sufficiency gate outputs. No API key is required.


## 2. Reproducing All Experiments Step by Step

### Step 1 — Build the Pooled HotpotQA Corpus & BM25 Index
Downloads `hotpotqa/hotpot_qa` (`distractor` config, train + validation splits), extracts all context paragraphs (text + titles + sentence boundaries only; **no** questions, answers, or supporting-fact labels), and deduplicates by `(title, text)`:
- Raw paragraphs: `973,367` (`899,667` train + `73,700` validation)
- Deduplicated corpus: **`509,315` paragraphs** (`507,494` unique titles; see `corpus.jsonl.stats.json`)

```bash
python build_corpus.py --out corpus.jsonl

# Optional: reproduce BM25 retrieval depth table on train_holdout
python bm25_retrieve.py --corpus corpus.jsonl --split train_holdout --k 5 10 20 50 100
```
The BM25 index (`bm25s`, `k1=1.2, b=0.75`, English stopwords + Snowball stemmer over `"{title}. {text}"`) is automatically built and cached to `bm25_index/` on first run.

### Step 2 — Strict Data Split Protocol
- **`train_tune` (N = 40):** Tiny random training slice strictly disjoint from `train_holdout` and `dev`, used only for initial prompt/JSON formatting sanity checks.
- **`train_holdout` (N = 2,000, fixed IDs in `train_holdout_ids.json`, seed=42):** Used for **all** baseline comparisons, controlled ablations, and method selection.
- **`dev` (N = 7,405, HotpotQA official validation split):** Kept strictly untouched during development and evaluated **once** after freezing the final method (`mhr_adaptive`). *(Note: `dev_bm25_top20.json` was generated in Step 1 solely to verify retrieval indexing; no dev answers or supporting-fact labels were used for any design or tuning decision.)*

### Step 3 — Baselines & Controlled Ablations on `train_holdout` (N = 2,000)
All runs use `mistral-small-latest`, `temperature=0.0`, and resumable `cache.jsonl`. The multi-hop runner supports both `--backend batch` and `--backend realtime`. The baseline runner uses realtime API calls.

```bash
# Single-hop baselines (Step 2, rag_baseline.py)
python rag_baseline.py --split train_holdout --mode closed_book --run_name closed_book
python rag_baseline.py --split train_holdout --mode rag --k 5 --run_name bm25_k5
python rag_baseline.py --split train_holdout --mode oracle --run_name oracle

# Fair evidence-budget control: single-hop BM25 k=10
python multihop_rag.py --split train_holdout --mode direct_bm25 --k1 10 --backend batch --run_name bm25_k10

# Ablation: Week 10 CoT reasoning only (single-hop k=5, no Hop-2 retrieval)
python multihop_rag.py --split train_holdout --mode cot_only --k1 5 --backend batch --run_name bm25_k5_cot

# Ablation: Adaptive 2-Hop without Entity-Title Anchoring (pure BM25 Hop-2)
python multihop_rag.py --split train_holdout --mode adaptive --no_title_anchor --k1 5 --k2 5 --backend batch --run_name mhr_adaptive_notitle

# Ablation: Always-2-Hop without Sufficiency Gate (unconditional 2.0 calls/q)
python multihop_rag.py --split train_holdout --mode always_2hop --k1 5 --k2 5 --backend batch --run_name mhr_always_2hop

# Full Proposed System (MHR-Harness): Adaptive Sufficiency Gate + Title-Anchored Hop-2 + CoT
python multihop_rag.py --split train_holdout --mode adaptive --k1 5 --k2 5 --backend batch --run_name mhr_adaptive

# Ablation: 2-Hop retrieved evidence + Direct non-CoT reader (isolates Stage-2 CoT)
python multihop_rag.py --split train_holdout --mode direct_from_cache \
    --retrieval_cache runs/train_holdout/mhr_adaptive/cache.jsonl \
    --k1 5 --k2 5 --backend batch --run_name mhr_direct_reader
```

### Step 4 — Final Frozen Evaluation on Full HotpotQA `dev` (N = 7,405)
```bash
# Baseline on Dev
python multihop_rag.py --split dev --mode direct_bm25 --k1 5 --backend batch --run_name bm25_k5

# Final frozen MHR-Harness on Dev (produces official submission predictions)
python multihop_rag.py --split dev --mode adaptive --k1 5 --k2 5 --backend batch --run_name mhr_adaptive
```

### Step 5 — Official HotpotQA Evaluation, Diagnostics & Figures
```bash
# Generate gold_dev.json + type/level breakdown via evaluate.py
python evaluate.py --pred runs/dev/mhr_adaptive/pred.json --split dev

# Verify exact numbers with the UNTOUCHED official HotpotQA script
python hotpot_evaluate_v1.py runs/dev/mhr_adaptive/pred.json gold_dev.json
python hotpot_evaluate_v1.py runs/dev/bm25_k5/pred.json gold_dev.json

# Deep diagnostics: retrieval migration, gate calibration, title-anchor recall, McNemar/bootstrap p-values, case studies
python analyze_multihop.py --run runs/dev/mhr_adaptive --baseline runs/dev/bm25_k5 --split dev --cases 3

# Regenerate ACL 2026 vector PDF/PNG figures directly from saved caches
python generate_figures.py --out_dir figures
```

---

## 3. Summary of Verified Results

### A. Development & Controlled Ablations (`train_holdout`, N = 2,000, `mistral-small-latest`, `T = 0.0`)

| Method | EM | F1 | Bridge EM | Comp EM | AllGold | Calls/Q | Avg Tok/Q | Saved Predictions |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Closed-book | `0.3490` | `0.4160` | `0.2763` | `0.6528` | `0.0%` | 1.00 | 105 | `runs/train_holdout/closed_book/pred.json` |
| BM25 `k=5` Direct | `0.5685` | `0.6433` | `0.5335` | `0.7150` | `41.4%` | 1.00 | 657 | `runs/train_holdout/bm25_k5/pred.json` |
| BM25 `k=10` Direct | `0.5920` | `0.6700` | `0.5595` | `0.7280` | `51.5%` | 1.00 | 1,244 | `runs/train_holdout/bm25_k10/pred.json` |
| BM25 `k=5` + CoT Only | `0.6025` | `0.6908` | `0.5651` | `0.7591` | `41.4%` | 1.00 | 891 | `runs/train_holdout/bm25_k5_cot/pred.json` |
| `MHR-Harness` w/o Title Anchor | `0.6790` | `0.7620` | `0.6586` | `0.7642` | `67.8%` | 1.48 | 1,828 | `runs/train_holdout/mhr_adaptive_notitle/pred.json` |
| `MHR-Harness` Always-2-Hop (no gate) | `0.6870` | `0.7695` | `0.6654` | `0.7772` | `76.6%` | 2.00 | 2,394 | `runs/train_holdout/mhr_always_2hop/pred.json` |
| `MHR-Harness` + Direct Reader (no CoT)* | `0.6885` | `0.7674` | `0.6753` | `0.7435` | `71.3%` | 1.00* | 915* | `runs/train_holdout/mhr_direct_reader/pred.json` |
| **`MHR-Harness` (Full, Proposed)** | **`0.7015`** | **`0.7805`** | **`0.6815`** | **`0.7850`** | `71.3%` | **1.49** | **1,838** | `runs/train_holdout/mhr_adaptive/pred.json` |
| Oracle (2 Gold Paragraphs) | `0.8115` | `0.8891` | `0.8154` | `0.7953` | `100.0%` | 1.00 | 334 | `runs/train_holdout/oracle/pred.json` |

*\*Reader-only pass over the cached 2-hop retrieved paragraphs from `mhr_adaptive`.*

### B. Final Frozen Evaluation on Official HotpotQA Dev (`N = 7,405`, 100% `level=hard`)

Verified with untouched `hotpot_evaluate_v1.py`:

| Method | Official EM | Official F1 | Bridge EM / F1 | Comp EM / F1 | AllGold | Calls/Q | Avg Tok/Q |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 `k=5` Direct Baseline | `0.4344` | `0.5507` | `0.3841` / `0.5084` | `0.6348` / `0.7188` | `37.4%` | 1.00 | 656 |
| **`MHR-Harness` (Frozen Final)** | **`0.5403`** | **`0.6788`** | **`0.5034`** / **`0.6547`** | **`0.6873`** / **`0.7748`** | **`68.3%`** | **1.52** | **1,897** |
| **Gain (Paired Significance)** | **`+0.1059`** | **`+0.1281`** | **`+0.1193`** / **`+0.1463`** | **`+0.0525`** / **`+0.0560`** | **`+30.9 pts`** | `+0.52` | `+1,241` |

- Paired significance on Dev (`N = 7,405`): McNemar **1,124 wins vs. 340 losses** ($p = 4.51 \times 10^{-93}$); paired bootstrap $p < 0.0002$.
- Official Dev submission predictions file: **`runs/dev/mhr_adaptive/pred.json`** (verified: `7,405` answers, `0` missing, `0` empty).

---

## 4. Repository Structure

| File / Directory | Description |
|---|---|
| `build_corpus.py` | Constructs the deduplicated pooled HotpotQA retrieval corpus (`509,315` paragraphs) |
| `common.py` | Shared data loading, BM25 retrieval and API key configuration |
`BM25Retriever` |
| `bm25_retrieve.py` | BM25 retrieval evaluation (`Recall@k`, `AllGold@k`) over the pooled corpus |
| `rag_baseline.py` | Single-hop baseline runner (`closed_book`, `rag`, `oracle`) |
| `multihop_rag.py` | **`MHR-Harness`** implementation (Tools/Skills/Harness, realtime & Mistral Batch API, all ablation modes) |
| `evaluate.py` | Official HotpotQA EM/F1 scorer with bridge/comparison and easy/medium/hard breakdowns |
| `hotpot_evaluate_v1.py` | Untouched official HotpotQA evaluation script |
| `analyze_by_retrieval.py` | Retrieval-bucket (`0/2`, `1/2`, `2/2` gold) accuracy breakdown |
| `analyze_multihop.py` | Retrieval-bucket migration, gate calibration, title-anchor rescue rate, McNemar/bootstrap tests, error taxonomy, and case studies |
| `generate_figures.py` | Regenerates all 3 ACL 2026 vector PDF/PNG figures from saved `cache.jsonl` logs |
| `results/` | Saved evaluation logs and diagnostic outputs matching all reported tables |
| `runs/` | Saved `pred.json`, `config.json`, and `cache.jsonl` for every holdout and Dev run |
| `figures/` | Publication-ready PDF & PNG plots for the ACL 2026 report |
| `tests/` | Unit tests for answer parsing, title matching and gate logic |
| `requirements.txt` | Pinned Python dependencies |