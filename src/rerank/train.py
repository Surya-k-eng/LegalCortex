"""train.py -- train and freeze the reranker.

  python -m src.rerank.train --dense sbert:BAAI/bge-small-en-v1.5

Steps (all printed and written to logs/rerank_training.md):
  1. read data/training/pairs.jsonl (train questions + held-out validation questions; no public question,
     reference passage or case is in it -- tests/test_rerank.py checks that)
  2. fit BOTH configurations on the TRAIN questions only
  3. score each on the held-out validation questions (rank the labelled candidates of each question)
  4. pick the configuration with the higher validation MRR@5 (tie -> pointwise, declared in advance)
  5. retrain BOTH on all pairs and freeze them to models/reranker_<config>.json
This file never reads Q01-Q10; evaluate.py does that once, after the models are frozen.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..search.index import DEFAULT_DENSE, DenseIndex, Searcher, SparseIndex, load_corpus
from . import model as M
from .features import FEATURES, QueryContext, featurize

ROOT = Path(__file__).resolve().parents[2]
PAIRS = ROOT / "data" / "training" / "pairs.jsonl"
MODELS = ROOT / "models"
LOGS = ROOT / "logs"
K = 5


def load_pairs(path=PAIRS) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf8") if l.strip()]


def build_matrix(searcher, rows: list[dict]):
    corpus = searcher.corpus
    index = {p: i for i, p in enumerate(corpus.pid)}
    ctx: dict[str, QueryContext] = {}
    X = []
    for r in rows:
        if r["passage_id"] not in index:
            raise KeyError(f"{r['passage_id']} is not a passage of the current corpus (chunker changed?)")
        if r["question_id"] not in ctx:
            ctx[r["question_id"]] = QueryContext(searcher, r["question"])
        i = index[r["passage_id"]]
        if corpus.text[i] != r["text"]:
            raise ValueError(f"text of {r['passage_id']} differs from the labelled text")
        X.append(featurize(ctx[r["question_id"]], corpus, i))
    return np.array(X), np.array([r["label"] for r in rows]), [r["question_id"] for r in rows]


def rank_metrics(scores: np.ndarray, labels: np.ndarray, qids: list[str], k: int = K) -> dict:
    """Rank each question's labelled candidates by score; MRR@k and Recall@k (fraction of its positives in top k)."""
    mrr, rec, per = [], [], {}
    for q in sorted(set(qids)):
        idx = [i for i, qq in enumerate(qids) if qq == q]
        order = sorted(idx, key=lambda i: (-scores[i], i))[:k]          # stable tie-break by row order
        hits = [labels[i] for i in order]
        rr = next((1 / (n + 1) for n, h in enumerate(hits) if h), 0.0)
        npos = int(sum(labels[i] for i in idx))
        rc = sum(hits) / npos if npos else 0.0
        mrr.append(rr); rec.append(rc); per[q] = {"mrr@5": rr, "recall@5": rc, "n_candidates": len(idx)}
    return {"mrr@5": float(np.mean(mrr)), "recall@5": float(np.mean(rec)), "per_question": per}


def run(dense: str = DEFAULT_DENSE, pairs=PAIRS, models_dir=MODELS, logs_dir=LOGS) -> dict:
    t0 = time.perf_counter()
    corpus = load_corpus()
    searcher = Searcher(corpus, SparseIndex(corpus), DenseIndex(corpus, dense))
    rows = load_pairs(pairs)
    X, y, qids = build_matrix(searcher, rows)
    is_val = np.array([r["role"] == "validation" for r in rows])
    tr, va = ~is_val, is_val
    out = {"human_verified": int(sum(bool(r.get("human_verified")) for r in rows)), "dense": dense, "n_pairs": len(rows), "n_positive": int(y.sum()),
           "train_questions": sorted({q for q, v in zip(qids, is_val) if not v}),
           "validation_questions": sorted({q for q, v in zip(qids, is_val) if v}), "validation": {}}
    qa = np.array(qids)
    for cfg in M.CONFIGS:
        mdl = M.fit(cfg, X[tr], y[tr], list(qa[tr]))
        out["validation"][cfg] = rank_metrics(M.score(mdl, X[va]), y[va], list(qa[va]))
        out["validation"][cfg]["weights"] = dict(zip(FEATURES, np.round(mdl["weights"], 3).tolist()))
    # reference points on the same validation candidates: what each first-stage signal alone would do
    out["validation"]["bm25_only"] = rank_metrics(X[va][:, 0], y[va], list(qa[va]))
    out["validation"]["dense_only"] = rank_metrics(X[va][:, 1], y[va], list(qa[va]))
    a, b = (out["validation"][c]["mrr@5"] for c in M.CONFIGS)
    out["selected"] = M.CONFIGS[1] if b > a else M.CONFIGS[0]
    for cfg in M.CONFIGS:                                       # retrain on ALL pairs, then freeze
        M.save(M.fit(cfg, X, y, qids), Path(models_dir) / f"reranker_{cfg}.json", training_file=pairs,
               n_pairs=len(rows), n_questions=len(set(qids)))
    out["seconds"] = round(time.perf_counter() - t0, 1)
    Path(logs_dir).mkdir(exist_ok=True)
    (Path(logs_dir) / "rerank_training.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    (Path(logs_dir) / "rerank_training.md").write_text(report(out), encoding="utf8")
    return out


def report(o: dict) -> str:
    L = [f"# Reranker training log", "",
         f"- dense backend: `{o['dense']}`; pairs: {o['n_pairs']} ({o['n_positive']} relevant), human-verified: {o['human_verified']}/{o['n_pairs']}",
         f"- train questions: {', '.join(o['train_questions'])}", f"- validation questions: {', '.join(o['validation_questions'])}", "",
         "Validation = rank the labelled candidates of each held-out question (whole case families held out).", "",
         "| config | val MRR@5 | val Recall@5 |", "|---|---|---|"]
    for c in (*M.CONFIGS, "bm25_only", "dense_only"):
        v = o["validation"][c]; L.append(f"| {c} | {v['mrr@5']:.2f} | {v['recall@5']:.2f} |")
    L += ["", f"**Selected by validation MRR@5: `{o['selected']}`** (tie -> pointwise). Both configurations were then retrained "
          "on all pairs and frozen.", "", "Weights learned on the training questions only (standardised features):", ""]
    for c in M.CONFIGS:
        L.append(f"- {c}: " + ", ".join(f"{k}={v:+.2f}" for k, v in o["validation"][c]["weights"].items()))
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", default=DEFAULT_DENSE)
    a = ap.parse_args()
    res = run(a.dense)
    print(report(res))
