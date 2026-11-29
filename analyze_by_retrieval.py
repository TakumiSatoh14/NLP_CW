"""
Answer accuracy split by how much gold evidence the retriever actually found.
No API calls: reads a finished run's cache.jsonl.

    python analyze_by_retrieval.py --run runs/train_holdout/bm25_k5

Groups each question by #gold paragraphs (by title) among the retrieved ones:
    0/2 = no evidence, 1/2 = half the evidence, 2/2 = full evidence
and reports EM/F1 per group (overall and per question type).
Uses gold titles for ANALYSIS only -> run on train_holdout during development.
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

    stats = defaultdict(lambda: [0.0, 0.0, 0])
    for ex in load_split(args.split, mock=args.mock):
        if ex["id"] not in cache:
            continue
        r = cache[ex["id"]]
        gold = set(ex["supporting_facts"]["title"])
        found = len(gold & set(r["retrieved"]))
        bucket = f"{found}/{len(gold)} gold"
        em = float(exact_match_score(r["answer"], ex["answer"]))
        f1 = f1_score(r["answer"], ex["answer"])[0]
        for key in (("ALL", bucket), (ex["type"], bucket), ("ALL", "total"), (ex["type"], "total")):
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
