"""
Build the paragraph corpus that we search over.

We collect all Wikipedia paragraphs from the HotpotQA training and validation
sets (distractor version), remove duplicates, and save them in one corpus.

Usage:
    python build_corpus.py --out corpus.jsonl

Each line of corpus.jsonl looks like:
    {"doc_id": int, "title": str, "sentences": [str, ...], "text": str}

Notes:
- We treat two paragraphs as duplicates only if both their titles and full
  text are identical.
- We keep the original sentences in each paragraph so that sentence numbers
  stay consistent with HotpotQA's supporting facts.
- The corpus contains only Wikipedia paragraphs. Questions, answers and
  supporting facts are never included.
"""
import argparse
import json
from collections import Counter


def iter_paragraphs(split):
    """Go through every question and return each of its paragraphs as (title, sentences)."""
    for ex in split:
        ctx = ex["context"]
        # In the Hugging Face version, each question has ~10 paragraphs:
        # context = {"title": [title1, title2, ...], "sentences": [[...], [...], ...]}
        for title, sents in zip(ctx["title"], ctx["sentences"]):
            yield title, list(sents)


def build(splits):
    """Remove duplicate paragraphs and return the corpus plus some counts."""
    # seen: (title, text) -> doc_id, used to skip duplicates
    corpus, seen = [], {}
    total, per_split = 0, Counter()
    for name, split in splits.items():
        for title, sents in iter_paragraphs(split):
            total += 1
            per_split[name] += 1
            text = "".join(sents)  # the sentences already include their leading spaces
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
    ap.add_argument("--mock",
                    help="use a small local JSON file instead of downloading "
                         "HotpotQA (for testing)")
    args = ap.parse_args()

    # Load HotpotQA (or a small test file)
    if args.mock:
        splits = json.load(open(args.mock))
    else:
        from datasets import load_dataset
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor")
        splits = {"train": ds["train"], "validation": ds["validation"]}

    corpus, stats = build(splits)

    # Save the corpus and its statistics
    with open(args.out, "w") as f:
        for d in corpus:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    json.dump(stats, open(args.out + ".stats.json", "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
