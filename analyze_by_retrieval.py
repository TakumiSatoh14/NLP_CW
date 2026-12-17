"""
Show how answer accuracy depends on how many gold paragraphs were retrieved.

For each question we count how many of its two gold paragraphs (matched by
title) were among the retrieved paragraphs:
    0/2 = none found, 1/2 = one found, 2/2 = both found
Then we report EM/F1 for each group, overall and per question type.

It only reads the cache.jsonl of a finished run, so no API calls are made.

Usage:
    python analyze_by_retrieval.py --run runs/train_holdout/bm25_k5

The gold titles are only used here, for analysis after the run. The QA
system itself never sees them.
"""
import argparse
import json
import os
from collections import defaultdict

from hotpot_evaluate_v1 import exact_match_score, f1_score

from common import load_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run directory containing cache.jsonl")
    ap.add_argument("--split", choices=["train_holdout", "dev"], default="train_holdout")
    ap.add_argument("--mock", help=argparse.SUPPRESS)
    args = ap.parse_args()

    cache = {}
    for line in open(os.path.join(args.run, "cache.jsonl")):
        r = json.loads(line)
        cache[r["id"]] = r

    # (type, group) -> [sum of EM, sum of F1, number of questions]
    stats = defaultdict(lambda: [0.0, 0.0, 0])
    for ex in load_split(args.split, mock=args.mock):
        if ex["id"] not in cache:
            continue  # question not in this run (e.g. a run made with --limit)
        r = cache[ex["id"]]
        gold = set(ex["supporting_facts"]["title"])
        found = len(gold & set(r["retrieved"]))
        bucket = f"{found}/{len(gold)} gold"
        em = float(exact_match_score(r["answer"], ex["answer"]))
        f1 = f1_score(r["answer"], ex["answer"])[0]
        # Add this question to its group, and to the totals
        for key in (("ALL", bucket), (ex["type"], bucket),
                    ("ALL", "total"), (ex["type"], "total")):
            s = stats[key]
            s[0] += em
            s[1] += f1
            s[2] += 1

    print(f"{'type':<12}{'evidence':<12}{'n':>6}{'share':>8}{'EM':>8}{'F1':>8}")
    for t in ("ALL", "bridge", "comparison"):
        tot = stats[(t, "total")][2]
        for b in sorted(k[1] for k in stats if k[0] == t and k[1] != "total") + ["total"]:
            em, f1, n = stats[(t, b)]
            if n:
                print(f"{t:<12}{b:<12}{n:>6}{n/tot:>8.1%}{em/n:>8.4f}{f1/n:>8.4f}")
        print()


if __name__ == "__main__":
    main()
