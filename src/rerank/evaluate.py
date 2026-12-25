"""evaluate.py -- rerank the Hybrid top 20 for Q01-Q10 with the FROZEN rerankers; compare Recall@5 / MRR@5.

  python -m src.rerank.evaluate --dense sbert:BAAI/bge-small-en-v1.5

Run it after train.py.  It only loads models/reranker_*.json; it cannot train.  Same match rule as the search
evaluation (src/search/evaluate.py).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ..search.evaluate import filters_of, load_queries, load_refs, score_query
from ..search.index import DEFAULT_DENSE, DenseIndex, Searcher, SparseIndex, load_corpus
from . import model as M
from .features import QueryContext, featurize

ROOT = Path(__file__).resolve().parents[2]
POOL = 20


def rerank(searcher, mdl: dict, question: str, filters: dict | None, pool: int = POOL):
    cands, _ = searcher.search("hybrid", question, filters, k=pool)
    ctx = QueryContext(searcher, question)
    index = {p: i for i, p in enumerate(searcher.corpus.pid)}
    import numpy as np
    X = np.array([featurize(ctx, searcher.corpus, index[c["passage_id"]]) for c in cands])
    s = M.score(mdl, X)
    order = sorted(range(len(cands)), key=lambda n: (-s[n], n))
    return [dict(cands[n], rank=r, score=float(s[n]), hybrid_rank=cands[n]["rank"]) for r, n in enumerate(order, 1)]


def run(dense: str = DEFAULT_DENSE, models_dir=ROOT / "models", logs_dir=ROOT / "logs") -> dict:
    corpus = load_corpus()
    searcher = Searcher(corpus, SparseIndex(corpus), DenseIndex(corpus, dense))
    queries, refs = load_queries(), load_refs()
    mdls = {c: M.load(Path(models_dir) / f"reranker_{c}.json") for c in M.CONFIGS}
    keys = ("recall@5", "mrr@5", "doc_recall@5", "doc_mrr@5")
    per = {"hybrid": {}, **{c: {} for c in M.CONFIGS}}
    lat = {c: [] for c in M.CONFIGS}
    for q in queries:
        qid, f = q["query_id"], filters_of(q)
        base, _ = searcher.search("hybrid", q["question"], f, k=POOL)
        per["hybrid"][qid] = score_query(base, refs[qid])
        for c, mdl in mdls.items():
            t = time.perf_counter(); res = rerank(searcher, mdl, q["question"], f); lat[c].append(time.perf_counter() - t)
            per[c][qid] = score_query(res, refs[qid])
    out = {"dense": dense, "pool": POOL, "frozen_models": {c: m["trained_on"] for c, m in mdls.items()}, "per_query": per,
           "mean": {m: {k: sum(v[k] for v in d.values()) / len(d) for k in keys} for m, d in per.items()},
           "rerank_seconds_median": {c: sorted(v)[len(v) // 2] for c, v in lat.items()}}
    Path(logs_dir).mkdir(exist_ok=True)
    (Path(logs_dir) / "rerank_eval.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    (Path(logs_dir) / "rerank_eval.md").write_text(report(out), encoding="utf8")
    return out


def report(o: dict) -> str:
    qids = list(o["per_query"]["hybrid"])
    L = [f"# Reranker vs Hybrid on Q01-Q10 (rerank the Hybrid top {o['pool']}, dense=`{o['dense']}`)", "",
         "| method | Recall@5 | MRR@5 | doc Recall@5 | doc MRR@5 | " + " | ".join(qids) + " |", "|---|---|---|---|---|" + "---|" * len(qids)]
    for m, mu in o["mean"].items():
        ranks = [str(o["per_query"][m][q]["first_hit_rank"] or "-") for q in qids]
        L.append(f"| {m} | {mu['recall@5']:.2f} | {mu['mrr@5']:.2f} | {mu['doc_recall@5']:.2f} | {mu['doc_mrr@5']:.2f} | " + " | ".join(ranks) + " |")
    L += ["", "(per-question columns = rank of the first matching passage in the top 5; '-' = none)", "",
          "Median rerank latency per question (feature building + scoring, after the Hybrid search): "
          + ", ".join(f"{c} {s * 1000:.0f} ms" for c, s in o["rerank_seconds_median"].items())]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dense", default=DEFAULT_DENSE)
    print(report(run(ap.parse_args().dense)))
