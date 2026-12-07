"""FILTER 1 — BM25.

Given a query and its candidate tools, score every candidate with Okapi BM25,
keep the top-k, and save the picks to results/bm25_kept.json.

Runnable as a module:
    python -m toolselect.bm25            # default: 500 queries, top-5
Or through the thin CLI:
    python scripts/run_bm25.py --n 200 --k 5
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

from . import config
from .data import Example, tool_text

_TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25:
    """Okapi BM25. One index per query (~8 candidate docs), so cost is trivial."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.n_docs = len(corpus)
        self.doc_lens = [len(d) for d in corpus]
        self.avg_len = sum(self.doc_lens) / max(1, self.n_docs)
        self.tf: list[dict[str, int]] = [{} for _ in corpus]
        df: dict[str, int] = {}
        for i, doc in enumerate(corpus):
            for term in doc:
                self.tf[i][term] = self.tf[i].get(term, 0) + 1
            for term in set(doc):
                df[term] = df.get(term, 0) + 1
        # Classic Okapi idf: log((N - df + 0.5) / (df + 0.5) + 1)
        self.idf = {
            term: math.log((self.n_docs - d + 0.5) / (d + 0.5) + 1.0)
            for term, d in df.items()
        }

    def scores(self, query_tokens: list[str]) -> list[float]:
        out = []
        for i in range(self.n_docs):
            tf = self.tf[i]
            dl = self.doc_lens[i]
            norm = self.k1 * (1 - self.b + self.b * dl / max(1e-9, self.avg_len))
            score = 0.0
            for term in query_tokens:
                freq = tf.get(term)
                if freq:
                    score += self.idf.get(term, 0.0) * freq * (self.k1 + 1) / (freq + norm)
            out.append(score)
        return out


def ranked_for_query(ex: Example) -> list[str]:
    """All candidate tool names in BM25 score order, best first.

    The filter's whole output is this ranking. Any k — including the
    ground-truth k — is derived from it later by compare.py.
    """
    corpus = [tokenize(tool_text(t)) for t in ex.tools]
    scores = BM25(corpus).scores(tokenize(ex.query))
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return [ex.tools[i].get("name", "?") for i in order]


def run(subset: list[Example]) -> list[dict]:
    """Produce one record per query: the full ranked candidate list."""
    return [{"id": ex.id, "ranking": ranked_for_query(ex)} for ex in subset]


def save(picks: list[dict], seed: int,
         path: Path = config.RESULTS_DIR / "bm25_kept.json") -> Path:
    """Write the result file both filters share as their output contract."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "filter": "bm25",
        "n_queries": len(picks),
        "seed": seed,
        "picks": picks,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    from toolselect.data import load_examples, make_subset

    subset = make_subset(load_examples())
    picks = run(subset)
    out = save(picks, seed=config.SEED)
    print(f"saved {len(picks)} BM25 ranking records -> {out}")
    sys.exit(0)
