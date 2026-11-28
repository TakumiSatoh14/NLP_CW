"""
Build the pooled HotpotQA retrieval corpus (distractor config, train + validation).

Usage:
    python build_corpus.py --out corpus.jsonl

Each line of corpus.jsonl:
    {"doc_id": int, "title": str, "sentences": [str, ...], "text": str}

- Dedup key = (title, full paragraph text), as specified by the coursework.
- `sentences` keeps the original sentence list, so sentence index i == the
  index HotpotQA uses in supporting_facts (title, sent_id).
- Only document text + metadata go in. No answers, no supporting_facts.
"""
import argparse
import json
from collections import Counter


def iter_paragraphs(split):
    """Yield (title, sentences) for every paragraph in every example's context."""
    for ex in split:
        ctx = ex["context"]
        # HF format: context = {"title": [t1..t10], "sentences": [[s..], ..]}
        for title, sents in zip(ctx["title"], ctx["sentences"]):
            yield title, list(sents)


def build(splits):
    corpus, seen = [], {}
    total, per_split = 0, Counter()
    for name, split in splits.items():
        for title, sents in iter_paragraphs(split):
            total += 1
            per_split[name] += 1
            text = "".join(sents)          # HotpotQA sentences carry their own leading spaces
            key = (title, text)
            if key in seen:
                continue
            seen[key] = len(corpus)
            corpus.append({"doc_id": len(corpus), "title": title,
                           "sentences": sents, "text": text})
    stats = {
        "paragraphs_before_dedup": total,
        "paragraphs_per_split": dict(per_split),
        "paragraphs_after_dedup": len(corpus),
        "unique_titles": len({d["title"] for d in corpus}),
    }
    return corpus, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="corpus.jsonl")
    ap.add_argument("--mock", help="path to a local JSON file {split: [examples]} for testing")
    args = ap.parse_args()

    if args.mock:
        splits = json.load(open(args.mock))
    else:
        from datasets import load_dataset
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor")
        splits = {"train": ds["train"], "validation": ds["validation"]}

    corpus, stats = build(splits)
    with open(args.out, "w") as f:
        for d in corpus:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    json.dump(stats, open(args.out + ".stats.json", "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
