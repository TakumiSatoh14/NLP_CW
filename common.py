"""
Helper functions used by the other scripts: loading the API key, the corpus
and the data splits, and a BM25 retriever that saves its index to disk.
"""
import json
import os
import random

import bm25s
import Stemmer

HOLDOUT_FILE = "train_holdout_ids.json"


def load_api_key():
    """Read the Mistral API key from the environment, or from a .env file."""
    api_key = os.environ.get("MISTRAL_API_KEY")

    if not api_key and os.path.exists(".env"):
        with open(".env") as f:
            for line in f:
                line = line.strip()
                if line.startswith("MISTRAL_API_KEY="):
                    api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break

    if not api_key:
        raise SystemExit("MISTRAL_API_KEY is not set.")

    return api_key


def load_corpus(path="corpus.jsonl"):
    """Load the paragraph corpus made by build_corpus.py (one JSON per line)."""
    return [json.loads(l) for l in open(path)]


def load_split(split, holdout_file=HOLDOUT_FILE, holdout_size=2000, seed=42, mock=None):
    """
    Load the questions for one split.

    - "train_holdout": 2,000 training questions used for all development
      decisions (baselines, ablations, choosing the method).
    - "dev": the official HotpotQA validation set, used only for the final run.
    """
    hf_split = "validation" if split == "dev" else "train"
    if mock:
        data = json.load(open(mock))[hf_split]
    else:
        from datasets import load_dataset
        data = load_dataset("hotpotqa/hotpot_qa", "distractor", split=hf_split)
    # The holdout questions are picked at random once and saved to a file,
    # so every run uses exactly the same 2,000 questions.
    if split == "train_holdout":
        if os.path.exists(holdout_file):
            keep = set(json.load(open(holdout_file)))
        else:
            all_ids = sorted(ex["id"] for ex in data)
            keep = set(random.Random(seed).sample(all_ids, min(holdout_size, len(all_ids))))
            json.dump(sorted(keep), open(holdout_file, "w"))
        data = [ex for ex in data if ex["id"] in keep]
    return list(data)


class BM25Retriever:
    """
    BM25 search over "title. text" of every paragraph.

    Building the index takes a while, so it is built once and saved to
    cache_dir. Later runs just load it.
    """

    def __init__(self, corpus, cache_dir="bm25_index", k1=1.2, b=0.75):
        self.corpus = corpus
        self.stemmer = Stemmer.Stemmer("english")
        if os.path.isdir(cache_dir):
            self.bm25 = bm25s.BM25.load(cache_dir)
        else:
            texts = [f"{d['title']}. {d['text']}" for d in corpus]
            tok = bm25s.tokenize(texts, stopwords="en", stemmer=self.stemmer, show_progress=True)
            self.bm25 = bm25s.BM25(k1=k1, b=b)
            self.bm25.index(tok, show_progress=True)
            self.bm25.save(cache_dir)

    def search(self, queries, k):
        """Return the top-k paragraph ids and scores for each query."""
        tok = bm25s.tokenize(queries, stopwords="en", stemmer=self.stemmer, show_progress=False)
        ids, scores = self.bm25.retrieve(tok, k=k, show_progress=True, n_threads=-1)
        return ids, scores
