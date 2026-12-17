"""
Check how well BM25 finds the right paragraphs for each question.

For every question we search the whole corpus (not just the 10 paragraphs
that come with the question) and check whether the two gold paragraphs
are among the top-k results.

Usage:
    # On the 2,000 training holdout questions (default, used for development)
    python bm25_retrieve.py --corpus corpus.jsonl --split train_holdout --k 2 5 10 20

    # On the dev set (only to report retrieval numbers, never for tuning)
    python bm25_retrieve.py --corpus corpus.jsonl --split dev --k 2 5 10 20 \
        --save_run dev_bm25_top20.json

We index "title. text" for each paragraph. Adding the title helps a lot
because many HotpotQA questions mention the entity by name.

The gold (supporting-fact) titles are only used to score the results,
never for searching.

Metrics:
  - Recall@k:  share of gold paragraphs found in the top-k, averaged over
               questions
  - AllGold@k: share of questions where BOTH gold paragraphs are in the
               top-k (this is what matters for two-hop questions)
"""
import argparse
import json
import os
import random

import bm25s
import Stemmer


def load_corpus(path):
    """Load the corpus made by build_corpus.py (one JSON per line)."""
    return [json.loads(l) for l in open(path)]


def build_index(corpus):
    """Build a BM25 index over "title. text" of every paragraph."""
    stemmer = Stemmer.Stemmer("english")
    texts = [f"{d['title']}. {d['text']}" for d in corpus]
    tokens = bm25s.tokenize(texts, stopwords="en", stemmer=stemmer, show_progress=True)
    retriever = bm25s.BM25(k1=1.2, b=0.75)
    retriever.index(tokens, show_progress=True)
    return retriever, stemmer


def search(retriever, stemmer, queries, k):
    """Return the top-k paragraph ids and scores for each query."""
    q_tokens = bm25s.tokenize(queries, stopwords="en", stemmer=stemmer, show_progress=False)
    ids, scores = retriever.retrieve(q_tokens, k=k, show_progress=True, n_threads=-1)
    return ids, scores


def evaluate(corpus, dev, ids, ks):
    """Compute Recall@k and AllGold@k for each k, comparing paragraph titles."""
    res = {}
    for k in ks:
        rec, allg = 0.0, 0
        for ex, row in zip(dev, ids):
            gold = set(ex["supporting_facts"]["title"])
            got = {corpus[i]["title"] for i in row[:k]}
            hit = len(gold & got)
            rec += hit / len(gold)
            allg += hit == len(gold)
        res[k] = {"recall": rec / len(dev), "all_gold": allg / len(dev)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus.jsonl")
    ap.add_argument("--k", type=int, nargs="+", default=[2, 5, 10, 20])
    ap.add_argument("--save_run",
                    help="save the top-k paragraph ids and scores for each question to this file")
    ap.add_argument("--mock",
                    help="use a small local JSON file instead of downloading "
                         "HotpotQA (for testing)")
    ap.add_argument("--split", choices=["train_holdout", "dev"], default="train_holdout",
                    help="train_holdout for development decisions; dev only for the final run")
    ap.add_argument("--holdout_size", type=int, default=2000)
    ap.add_argument("--holdout_file", default="train_holdout_ids.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    corpus = load_corpus(args.corpus)
    print(f"corpus size: {len(corpus):,}")
    retriever, stemmer = build_index(corpus)

    if args.split == "dev":
        print("WARNING: evaluating on Dev. Per the brief, only do this ONCE with the "
              "finalised method. Use --split train_holdout for all tuning/selection.")
    hf_split = "validation" if args.split == "dev" else "train"
    if args.mock:
        data = json.load(open(args.mock))[hf_split]
    else:
        from datasets import load_dataset
        data = load_dataset("hotpotqa/hotpot_qa", "distractor", split=hf_split)

    if args.split == "train_holdout":
        # A fixed random set of training questions used for all development
        # decisions. It is saved to a file so every run uses the same questions.
        if os.path.exists(args.holdout_file):
            ids_keep = set(json.load(open(args.holdout_file)))
        else:
            all_ids = sorted(ex["id"] for ex in data)
            n = min(args.holdout_size, len(all_ids))
            ids_keep = set(random.Random(args.seed).sample(all_ids, n))
            json.dump(sorted(ids_keep), open(args.holdout_file, "w"))
            print(f"created {args.holdout_file} ({len(ids_keep)} ids)")
        data = [ex for ex in data if ex["id"] in ids_keep]
    dev = data  # questions being evaluated
    print(f"evaluating on {args.split}: {len(dev):,} questions")

    kmax = max(args.k)
    ids, scores = search(retriever, stemmer, [ex["question"] for ex in dev], kmax)

    for k, m in evaluate(corpus, dev, ids, args.k).items():
        print(f"k={k:>3}  Recall@k={m['recall']:.4f}  AllGold@k={m['all_gold']:.4f}")

    if args.save_run:
        run = [{"id": ex["id"], "doc_ids": [int(i) for i in row],
                "scores": [float(s) for s in sc]}
               for ex, row, sc in zip(dev, ids, scores)]
        json.dump(run, open(args.save_run, "w"))
        print("saved", args.save_run)


if __name__ == "__main__":
    main()
