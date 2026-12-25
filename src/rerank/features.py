"""features.py -- the handful of query/passage features the reranker learns from.

Every feature depends only on (question text, passage text) and on the two first-stage indexes, never on a
passage's position in some candidate list.  That keeps a training pair (whose passage may not be in any
retrieval pool) and an inference candidate on exactly the same footing.
"""
from __future__ import annotations

import math
import re

import numpy as np

from ..search.index import tokenize

FEATURES = ["bm25_rel", "dense_cos", "term_cover", "bigram_cover", "best_sentence_cover", "number_cover", "log_len"]
_SENT = re.compile(r"(?<=[.;?!])\s+")
_NUM = re.compile(r"\d+")


class QueryContext:
    """Everything about one question that is reused for every passage scored against it."""

    def __init__(self, searcher, question: str):
        self.sc = searcher.sparse.scores(question)
        self.ds = searcher.dense.scores_from_vec(searcher.dense.encode_query(question))
        self.smax = max(float(self.sc.max()), 1e-9)      # whole-corpus max: same scale in training and inference
        toks = tokenize(question)
        self.terms = set(toks)
        self.bigrams = set(zip(toks, toks[1:]))
        self.nums = set(_NUM.findall(question))


def _cover(terms: set, toks: set) -> float:
    return len(terms & toks) / len(terms) if terms else 0.0


def featurize(ctx: QueryContext, corpus, i: int) -> np.ndarray:
    text = corpus.text[i]
    toks = tokenize(text)
    tset = set(toks)
    big = set(zip(toks, toks[1:]))
    best = max((_cover(ctx.terms, set(tokenize(s))) for s in _SENT.split(text) if s.strip()), default=0.0)
    return np.array([
        ctx.sc[i] / ctx.smax,
        float(ctx.ds[i]),
        _cover(ctx.terms, tset),
        len(ctx.bigrams & big) / len(ctx.bigrams) if ctx.bigrams else 0.0,
        best,
        len(ctx.nums & set(_NUM.findall(text))) / len(ctx.nums) if ctx.nums else 0.0,
        math.log(max(len(text), 1) / 1000.0),
    ], dtype=np.float64)
