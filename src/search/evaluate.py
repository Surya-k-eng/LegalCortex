"""evaluate.py -- score Sparse / Dense / Hybrid on the ten supplied cases (Q01-Q10).

Matching rule (declared, fixed before any comparison):
  A returned passage MATCHES a reference passage iff
      same document_id   AND   overlap_chars >= 0.5 * min(len(passage), len(reference span))
  (so tiny overlap is not enough, and a chunk longer or shorter than the reference still counts when it
  covers at least half of the smaller of the two).  Each reference is counted once.
Scores are computed on the first K=5 results:
  Recall@5  = references matched by any top-5 passage / number of references
  MRR@5     = 1 / rank of the first top-5 passage that matches any reference (0 if none)
Document-level scores (document_id match, duplicates removed before taking the top five) are reported too.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUERIES = ROOT / "data" / "evaluation" / "retrieval_queries.jsonl"
REFS = ROOT / "data" / "evaluation" / "retrieval_reference_passages.jsonl"
MATCH_FRACTION = 0.5
K = 5


def load_queries(path=QUERIES) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf8") if l.strip()]


def load_refs(path=REFS) -> dict[str, list[dict]]:
    return {r["query_id"]: r["relevant_passages"] for r in (json.loads(l) for l in open(path, encoding="utf8") if l.strip())}


def filters_of(q: dict) -> dict:
    return {k: q.get(k) for k in ("court", "document_type", "decision_date_to", "decision_date_from") if q.get(k)}


def matches(passage: dict, ref: dict, frac: float = MATCH_FRACTION) -> bool:
    if passage["document_id"] != ref["document_id"]:
        return False
    ov = min(passage["char_end"], ref["offset_end"]) - max(passage["char_start"], ref["offset_start"])
    smaller = min(passage["char_end"] - passage["char_start"], ref["offset_end"] - ref["offset_start"])
    return ov > 0 and ov >= frac * smaller


def score_query(results: list[dict], refs: list[dict], k: int = K) -> dict:
    top = results[:k]
    found = [any(matches(p, r) for p in top) for r in refs]
    first = next((i for i, p in enumerate(top, 1) if any(matches(p, r) for r in refs)), None)
    docs, seen = [], set()
    for p in results:                                  # dedupe documents BEFORE taking the top five
        if p["document_id"] not in seen:
            seen.add(p["document_id"]); docs.append(p["document_id"])
    top_docs = docs[:k]
    ref_docs = {r["document_id"] for r in refs}
    dfirst = next((i for i, d in enumerate(top_docs, 1) if d in ref_docs), None)
    return {"recall@5": sum(found) / len(refs), "mrr@5": 1 / first if first else 0.0, "first_hit_rank": first,
            "doc_recall@5": len(ref_docs & set(top_docs)) / len(ref_docs), "doc_mrr@5": 1 / dfirst if dfirst else 0.0}


def evaluate(searcher, methods=("sparse", "dense", "hybrid"), queries=None, refs=None, pool: int = 100) -> dict:
    queries, refs = queries or load_queries(), refs or load_refs()
    out = {}
    for m in methods:
        per = {}
        for q in queries:
            res, _ = searcher.search(m, q["question"], filters_of(q), k=20, pool=pool)
            per[q["query_id"]] = score_query(res, refs[q["query_id"]])
        keys = ("recall@5", "mrr@5", "doc_recall@5", "doc_mrr@5")
        out[m] = {"per_query": per, "mean": {k: sum(v[k] for v in per.values()) / len(per) for k in keys}}
    return out


def table(ev: dict) -> str:
    qids = list(next(iter(ev.values()))["per_query"])
    lines = ["| method | Recall@5 | MRR@5 | doc Recall@5 | doc MRR@5 | " + " | ".join(qids) + " |",
             "|---|---|---|---|---|" + "---|" * len(qids)]
    for m, r in ev.items():
        mu = r["mean"]
        ranks = [str(r["per_query"][q]["first_hit_rank"] or "-") for q in qids]
        lines.append(f"| {m} | {mu['recall@5']:.2f} | {mu['mrr@5']:.2f} | {mu['doc_recall@5']:.2f} | "
                     f"{mu['doc_mrr@5']:.2f} | " + " | ".join(ranks) + " |")
    lines.append("\n(per-question columns = rank of first matching passage within the top 5; '-' = none)")
    return "\n".join(lines)
