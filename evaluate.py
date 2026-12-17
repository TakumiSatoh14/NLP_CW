"""
Score a prediction file with EM and F1.

The scoring uses the functions from the official HotpotQA script
(hotpot_evaluate_v1.py), so the numbers are the same as the official ones.
Besides the overall score, it also shows scores per question type
(bridge / comparison) and per level (easy / medium / hard).

Usage:
    python evaluate.py --pred runs/train_holdout/bm25_k5/pred.json --split train_holdout

It also saves the gold answers as gold_<split>.json in the official format.
This lets you check the final dev numbers with the unmodified official script:
    python hotpot_evaluate_v1.py runs/dev/<run>/pred.json gold_dev.json
"""
import argparse
import json
from collections import defaultdict

from hotpot_evaluate_v1 import exact_match_score, f1_score

from common import load_split


def to_official_gold(data):
    """Convert the questions into the gold-file format used by the official script."""
    return [{"_id": ex["id"], "answer": ex["answer"],
             "supporting_facts": [[t, s] for t, s in zip(ex["supporting_facts"]["title"],
                                                         ex["supporting_facts"]["sent_id"])]}
            for ex in data]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--split", choices=["train_holdout", "dev"], default="train_holdout")
    ap.add_argument("--mock", help=argparse.SUPPRESS)
    args = ap.parse_args()

    data = load_split(args.split, mock=args.mock)
    json.dump(to_official_gold(data), open(f"gold_{args.split}.json", "w"))
    pred = json.load(open(args.pred))["answer"]

    missing = [ex["id"] for ex in data if ex["id"] not in pred]
    if missing:
        print(f"NOTE: {len(missing)} gold questions have no prediction (scored as 0). "
              "Expected if you used --limit.")

    # For each group: [sum of EM, sum of F1, number of questions]
    groups = defaultdict(lambda: [0, 0.0, 0])
    for ex in data:
        p = pred.get(ex["id"], "")
        em = float(exact_match_score(p, ex["answer"]))
        f1 = f1_score(p, ex["answer"])[0]
        for g in ("ALL", f"type={ex['type']}", f"level={ex['level']}"):
            groups[g][0] += em
            groups[g][1] += f1
            groups[g][2] += 1

    print(f"{'group':<20}{'n':>7}{'EM':>9}{'F1':>9}")
    for g in sorted(groups, key=lambda x: (x != "ALL", x)):
        em, f1, n = groups[g]
        print(f"{g:<20}{n:>7}{em/n:>9.4f}{f1/n:>9.4f}")


if __name__ == "__main__":
    main()
