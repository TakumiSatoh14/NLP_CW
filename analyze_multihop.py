"""
Analyse a finished run of multihop_rag.py from its saved cache.jsonl.
No API calls are made.

It prints:
  1. EM/F1 overall, per question type and per level, with calls and tokens
  2. How many gold paragraphs were found after hop 1 and after hop 2
  3. How good the "enough to answer?" gate was (did it stop or search
     at the right time?)
  4. How often the title lookup found a missing gold paragraph
  5. Types of errors (wrong answer despite both gold paragraphs, stopped
     too early, hop-2 search missed, nothing found)
  6. With --baseline: significance tests against the baseline
  7. Example questions for the case studies

The gold labels are only used here, for analysis after the run. The QA
system itself never sees them.

Usage:
    # One run on its own
    python analyze_multihop.py --run runs/train_holdout/mhr_adaptive --split train_holdout

    # Compared with a baseline run
    python analyze_multihop.py --run runs/train_holdout/mhr_adaptive \
        --baseline runs/train_holdout/bm25_k5 --split train_holdout --cases 3
"""
import argparse
import json
import math
import os
import random
from collections import Counter, defaultdict

from common import load_split
from hotpot_evaluate_v1 import exact_match_score, f1_score


def load_cache(run_dir):
    """Load a run's cache.jsonl as {question id: record}."""
    cache = {}
    path = os.path.join(run_dir, "cache.jsonl")
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            cache[r["id"]] = r
    return cache


def paired_bootstrap_pvalue(scores_a, scores_b, n_boot=5000, seed=42):
    """
    Paired bootstrap test: is the average score of A different from B?

    We resample the per-question differences many times and check how often
    the average difference falls on either side of zero. Returns the observed
    difference and a two-sided p-value.
    """
    n = len(scores_a)
    diffs = [a - b for a, b in zip(scores_a, scores_b)]
    obs = sum(diffs) / n
    rng = random.Random(seed)
    ge = 0
    le = 0
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        if s >= 0:
            ge += 1
        if s <= 0:
            le += 1
    p = 2.0 * min(ge, le) / n_boot
    return obs, min(1.0, p)


def mcnemar_pvalue(em_a, em_b):
    """
    McNemar test on EM (with continuity correction).

    b = questions A gets right and B gets wrong, c = the opposite.
    Returns (b, c, p-value).
    """
    b = sum(1 for a, x in zip(em_a, em_b) if a == 1.0 and x == 0.0)
    c = sum(1 for a, x in zip(em_a, em_b) if a == 0.0 and x == 1.0)
    if b + c == 0:
        return b, c, 1.0
    # Chi-square with 1 degree of freedom; erfc turns it into a p-value
    chi2 = (abs(b - c) - 1.0) ** 2 / (b + c)
    p = math.erfc(math.sqrt(chi2 / 2.0))
    return b, c, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="target run directory (containing cache.jsonl)")
    ap.add_argument("--baseline", help="optional baseline run directory for paired comparison")
    ap.add_argument("--split", choices=["train_holdout", "dev"], default="train_holdout")
    ap.add_argument("--cases", type=int, default=3, help="number of case studies per category")
    ap.add_argument("--out_json", help="optional path to write structured summary JSON")
    args = ap.parse_args()

    data = load_split(args.split)
    cache = load_cache(args.run)
    base_cache = load_cache(args.baseline) if args.baseline else None

    # One row per question, with the scores and what was retrieved
    rows = []
    for ex in data:
        qid = ex["id"]
        if qid not in cache:
            continue
        r = cache[qid]
        gold_titles = set(ex["supporting_facts"]["title"])
        hop1_titles = set(r.get("hop1_titles", r.get("retrieved", [])))
        all_titles = set(r.get("retrieved", []))
        h1_hits = len(gold_titles & hop1_titles)
        all_hits = len(gold_titles & all_titles)
        em = float(exact_match_score(r["answer"], ex["answer"]))
        f1 = f1_score(r["answer"], ex["answer"])[0]

        # Baseline results for the same question, if a baseline was given
        b_em, b_f1, b_ans, b_hits = None, None, None, None
        if base_cache and qid in base_cache:
            br = base_cache[qid]
            b_em = float(exact_match_score(br["answer"], ex["answer"]))
            b_f1 = f1_score(br["answer"], ex["answer"])[0]
            b_ans = br["answer"]
            b_hits = len(gold_titles & set(br.get("retrieved", [])))

        rows.append({
            "id": qid,
            "question": ex["question"],
            "gold_answer": ex["answer"],
            "gold_titles": sorted(gold_titles),
            "type": ex["type"],
            "level": ex["level"],
            "status": r.get("status", "UNKNOWN"),
            "search_query": r.get("search_query", ""),
            "hop1_thought": r.get("hop1_thought", ""),
            "hop2_thought": r.get("hop2_thought", ""),
            "hop1_titles": r.get("hop1_titles", r.get("retrieved", [])),
            "hop2_titles": r.get("hop2_titles", []),
            "title_matched_titles": r.get("title_matched_titles", []),
            "answer": r["answer"],
            "h1_hits": h1_hits,
            "all_hits": all_hits,
            "n_gold": len(gold_titles),
            "em": em,
            "f1": f1,
            "num_calls": r.get("num_calls", 1),
            "prompt_tokens": r.get("prompt_tokens", 0),
            "completion_tokens": r.get("completion_tokens", 0),
            "base_em": b_em,
            "base_f1": b_f1,
            "base_answer": b_ans,
            "base_hits": b_hits,
        })

    n = len(rows)
    print(f"=== Run Analysis: {args.run} (split={args.split}, n={n}) ===\n")

    # 1. Scores overall, per type and per level, plus API calls and tokens
    def agg(sub):
        """Return (n, EM, F1, share with both gold, calls per question, tokens per question)."""
        if not sub:
            return (0, 0.0, 0.0, 0.0, 0.0, 0.0)
        m = len(sub)
        return (
            m,
            sum(x["em"] for x in sub) / m,
            sum(x["f1"] for x in sub) / m,
            sum(1 for x in sub if x["all_hits"] == x["n_gold"]) / m,
            sum(x["num_calls"] for x in sub) / m,
            sum(x["prompt_tokens"] + x["completion_tokens"] for x in sub) / m,
        )

    print(f"{'Group':<18}{'n':>6}{'EM':>9}{'F1':>9}{'AllGold':>10}{'Calls/Q':>9}{'Tok/Q':>9}")
    for label, sub in [
        ("ALL", rows),
        ("type=bridge", [x for x in rows if x["type"] == "bridge"]),
        ("type=comparison", [x for x in rows if x["type"] == "comparison"]),
        ("level=easy", [x for x in rows if x["level"] == "easy"]),
        ("level=medium", [x for x in rows if x["level"] == "medium"]),
        ("level=hard", [x for x in rows if x["level"] == "hard"]),
    ]:
        m, em, f1, ag, calls, tok = agg(sub)
        print(f"{label:<18}{m:>6}{em:>9.4f}{f1:>9.4f}{ag:>10.4f}{calls:>9.2f}{tok:>9.0f}")

    # 2. Number of gold paragraphs found after hop 1 vs. after hop 2
    print("\n--- Retrieval-Bucket Migration (Hop-1 -> Final Evidence) ---")
    for t_label, sub in [
        ("ALL", rows),
        ("bridge", [x for x in rows if x["type"] == "bridge"]),
        ("comparison", [x for x in rows if x["type"] == "comparison"]),
    ]:
        h1_all = sum(1 for x in sub if x["h1_hits"] == x["n_gold"]) / len(sub)
        fin_all = sum(1 for x in sub if x["all_hits"] == x["n_gold"]) / len(sub)
        print(f"\n[{t_label}] AllGold: Hop-1={h1_all:.4f} -> Final={fin_all:.4f} (delta={fin_all - h1_all:+.4f})")
        buckets = defaultdict(list)
        for x in sub:
            buckets[(x["h1_hits"], x["all_hits"])].append(x)
        print(f"  {'Transition':<14}{'n':>6}{'Share':>8}{'EM':>9}{'F1':>9}")
        for (h1, fin), items in sorted(buckets.items()):
            print(
                f"  {h1}/2 -> {fin}/2   {len(items):>6}{len(items)/len(sub):>8.1%}"
                f"{sum(i['em'] for i in items)/len(items):>9.4f}"
                f"{sum(i['f1'] for i in items)/len(items):>9.4f}"
            )

    # 3. Gate check: compare the gate's decision with how many gold paragraphs
    #    hop 1 really found (only for runs that use the gate)
    statuses = Counter(x["status"] for x in rows)
    if "SUFFICIENT" in statuses or "SEARCH" in statuses:
        print("\n--- Sufficiency Gate Calibration (vs. True Hop-1 Gold Count) ---")
        print(f"  {'Hop-1 Gold':<12}{'Status':<12}{'n':>6}{'Share':>8}{'EM':>9}{'F1':>9}{'Final 2/2':>11}")
        for h1 in (0, 1, 2):
            sub_h1 = [x for x in rows if x["h1_hits"] == h1]
            if not sub_h1:
                continue
            for st in ("SUFFICIENT", "SEARCH"):
                items = [x for x in sub_h1 if x["status"] == st]
                if not items:
                    continue
                ag = sum(1 for i in items if i["all_hits"] == i["n_gold"]) / len(items)
                print(
                    f"  {h1}/2 gold    {st:<12}{len(items):>6}{len(items)/len(sub_h1):>8.1%}"
                    f"{sum(i['em'] for i in items)/len(items):>9.4f}"
                    f"{sum(i['f1'] for i in items)/len(items):>9.4f}{ag:>11.1%}"
                )
        incomplete = [x for x in rows if x["h1_hits"] < x["n_gold"]]
        complete = [x for x in rows if x["h1_hits"] == x["n_gold"]]
        if incomplete:
            search_recall = sum(1 for x in incomplete if x["status"] == "SEARCH") / len(incomplete)
            premature = 1.0 - search_recall
            print(f"  -> Search Recall on incomplete Hop-1 (<2/2): {search_recall:.1%} (Premature Stop Rate: {premature:.1%})")
        if complete:
            eff_stop = sum(1 for x in complete if x["status"] == "SUFFICIENT") / len(complete)
            print(f"  -> Correct 1-Call Stop Rate on complete Hop-1 (2/2): {eff_stop:.1%}")

    # 3b. How often the title lookup found a gold paragraph that hop 1 missed
    searched_rows = [x for x in rows if x["status"] == "SEARCH"]
    if searched_rows and any(x["title_matched_titles"] for x in searched_rows):
        tm_any = sum(1 for x in searched_rows if x["title_matched_titles"])
        tm_new_gold = sum(
            1 for x in searched_rows
            if set(x["title_matched_titles"]) & (set(x["gold_titles"]) - set(x["hop1_titles"]))
        )
        all_new_gold = sum(
            1 for x in searched_rows
            if set(x["hop2_titles"]) & (set(x["gold_titles"]) - set(x["hop1_titles"]))
        )
        print("\n--- Hop-2 Title-Anchoring Contribution ---")
        print(
            f"  Searched questions: {len(searched_rows)} | Title-index matched: {tm_any} ({tm_any/len(searched_rows):.1%}) | "
            f"Missing gold rescued by Hop-2: {all_new_gold} | Directly rescued by Title-Anchor: {tm_new_gold} "
            f"({tm_new_gold/max(1, all_new_gold):.1%} of Hop-2 gold rescues)"
        )

    # 4. Sort the wrong answers (EM = 0) into error types
    errors = [x for x in rows if x["em"] == 0.0]
    print(f"\n--- Error Taxonomy (n_errors={len(errors)} / {n}, error_rate={len(errors)/n:.1%}) ---")
    err_cats = Counter()
    for x in errors:
        if x["all_hits"] == x["n_gold"]:
            err_cats["Reader/Synthesis error (had 2/2 gold)"] += 1
        elif x["status"] == "SUFFICIENT" and x["h1_hits"] < x["n_gold"]:
            err_cats["Premature stop (gate said SUFFICIENT with <2/2 gold)"] += 1
        elif x["h1_hits"] == 0 and x["all_hits"] == 0:
            err_cats["Total retrieval failure (0/2 -> 0/2 gold)"] += 1
        else:
            err_cats["Hop-2 retrieval miss (searched, still <2/2 gold)"] += 1
    for cat, cnt in err_cats.most_common():
        print(f"  {cat:<56} {cnt:>5} ({cnt/len(errors):>5.1%} of errors)")

    # 5. Significance tests against the baseline (same questions)
    if base_cache:
        paired = [x for x in rows if x["base_em"] is not None]
        if paired:
            em_a = [x["em"] for x in paired]
            em_b = [x["base_em"] for x in paired]
            f1_a = [x["f1"] for x in paired]
            f1_b = [x["base_f1"] for x in paired]
            d_em, p_em = paired_bootstrap_pvalue(em_a, em_b)
            d_f1, p_f1 = paired_bootstrap_pvalue(f1_a, f1_b)
            wins, losses, p_mcn = mcnemar_pvalue(em_a, em_b)
            print(f"\n--- Paired Significance vs. {args.baseline} (n={len(paired)}) ---")
            print(f"  EM delta : {d_em:+.4f} (bootstrap p={p_em:.4g}) | McNemar wins={wins}, losses={losses} (p={p_mcn:.4g})")
            print(f"  F1 delta : {d_f1:+.4f} (bootstrap p={p_f1:.4g})")

    # 6. Print a few example questions for each category
    if args.cases > 0:
        print("\n--- Representative Case Studies ---")
        categories = [
            ("BRIDGE WIN (1/2 -> 2/2, baseline wrong -> MHR right)",
             [x for x in rows if x["type"] == "bridge" and x["h1_hits"] == 1 and x["all_hits"] == 2
              and x["em"] == 1.0 and (x["base_em"] == 0.0 if base_cache else True)]),
            ("COMPARISON WIN (1/2 -> 2/2, baseline wrong -> MHR right)",
             [x for x in rows if x["type"] == "comparison" and x["h1_hits"] == 1 and x["all_hits"] == 2
              and x["em"] == 1.0 and (x["base_em"] == 0.0 if base_cache else True)]),
            ("FAILURE: Premature Stop (1/2 gold, gate said SUFFICIENT, wrong)",
             [x for x in rows if x["h1_hits"] == 1 and x["status"] == "SUFFICIENT" and x["em"] == 0.0]),
            ("FAILURE: Hop-2 Retrieval Miss (searched, stayed 1/2 gold, wrong)",
             [x for x in rows if x["h1_hits"] == 1 and x["all_hits"] == 1 and x["status"] == "SEARCH" and x["em"] == 0.0]),
            ("FAILURE: Reader/Synthesis Error (had 2/2 gold, wrong)",
             [x for x in rows if x["all_hits"] == 2 and x["em"] == 0.0]),
        ]
        for title, pool in categories:
            print(f"\n[{title}] (total={len(pool)})")
            for ex in pool[: args.cases]:
                print(f"  ID={ex['id']} | Q: {ex['question']}")
                print(f"    Gold: {ex['gold_answer']} | Gold Titles: {ex['gold_titles']}")
                if base_cache:
                    print(f"    Baseline ans: {ex['base_answer']} (EM={ex['base_em']:.0f})")
                print(f"    Status: {ex['status']} | Query: {ex['search_query']!r}")
                print(f"    Hop-1 thought: {ex['hop1_thought']}")
                if ex["hop2_titles"]:
                    print(f"    Hop-2 titles: {ex['hop2_titles']}")
                if ex["hop2_thought"]:
                    print(f"    Hop-2 thought: {ex['hop2_thought']}")
                print(f"    Pred: {ex['answer']} (EM={ex['em']:.0f}, F1={ex['f1']:.2f})")

    # Optionally save the main numbers as JSON
    if args.out_json:
        summary = {
            "run": args.run,
            "split": args.split,
            "n": n,
            "em": sum(x["em"] for x in rows) / n,
            "f1": sum(x["f1"] for x in rows) / n,
            "hop1_all_gold": sum(1 for x in rows if x["h1_hits"] == x["n_gold"]) / n,
            "final_all_gold": sum(1 for x in rows if x["all_hits"] == x["n_gold"]) / n,
            "avg_calls": sum(x["num_calls"] for x in rows) / n,
            "avg_prompt_tokens": sum(x["prompt_tokens"] for x in rows) / n,
            "avg_completion_tokens": sum(x["completion_tokens"] for x in rows) / n,
            "error_taxonomy": dict(err_cats),
        }
        with open(args.out_json, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
