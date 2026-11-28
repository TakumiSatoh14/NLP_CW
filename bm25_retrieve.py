"""
BM25 retrieval over the pooled corpus + evaluation on the HotpotQA dev set.

Usage:
    # development / tuning (default): fixed held-out subset of TRAIN
    python bm25_retrieve.py --corpus corpus.jsonl --split train_holdout --k 2 5 10 20
    # final evaluation, once, after the method is frozen
    python bm25_retrieve.py --corpus corpus.jsonl --split dev --k 2 5 10 20 --save_run dev_bm25_top20.json

Indexed text = title + paragraph text (title helps a lot on HotpotQA: many
questions name the entity). Retrieval searches the WHOLE pooled collection,
not the 10 paragraphs shipped with each question.

Evaluation uses dev supporting-fact TITLES only to score retrieval
(that's evaluation, not training — allowed).
Metrics:
  - Recall@k  : fraction of gold paragraphs found in top-k (avg over questions)
  - AllGold@k : fraction of questions with BOTH gold paragraphs in top-k
                (the one that matters for 2-hop QA)
"""
import argparse
import json
import os
import random

import bm25s
import Stemmer


def load_corpus(path):
    return [json.loads(l) for l in open(path)]


def build_index(corpus):
    stemmer = Stemmer.Stemmer("english")
    texts = [f"{d['title']}. {d['text']}" for d in corpus]
    tokens = bm25s.tokenize(texts, stopwords="en", stemmer=stemmer, show_progress=True)
    retriever = bm25s.BM25(k1=1.2, b=0.75)   # standard defaults; tune on a dev subset if you like
    retriever.index(tokens, show_progress=True)
    return retriever, stemmer


def search(retriever, stemmer, queries, k):
    q_tokens = bm25s.tokenize(queries, stopwords="en", stemmer=stemmer, show_progress=False)
    ids, scores = retriever.retrieve(q_tokens, k=k, show_progress=True, n_threads=-1)
    return ids, scores


def evaluate(corpus, dev, ids, ks):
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
    ap.add_argument("--save_run", help="save top-k retrieved doc_ids per dev question")
    ap.add_argument("--mock", help="local JSON {split: [examples]} for testing")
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
        # Fixed, saved subset of TRAIN used for all development decisions.
        # Exclude these ids from any SFT / few-shot example pool.
        if os.path.exists(args.holdout_file):
            ids_keep = set(json.load(open(args.holdout_file)))
        else:
            all_ids = sorted(ex["id"] for ex in data)
            ids_keep = set(random.Random(args.seed).sample(all_ids, min(args.holdout_size, len(all_ids))))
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
