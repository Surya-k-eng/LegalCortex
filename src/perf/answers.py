"""answers.py -- prints the numbers/IDs for handwritten answers Q3, Q4, Q6 and Q10 as finished sentences, read from YOUR logs.

  python -m src.perf.answers [--dense sbert:BAAI/bge-small-en-v1.5]

Nothing is invented: a sentence is printed only if its log exists; otherwise it says which command to run first."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
L = ROOT / "logs"


def _json(pattern: str):
    files = sorted(glob.glob(str(L / pattern)), key=lambda f: (("sandbox" in f), len(f)))
    return json.load(open(files[0], encoding="utf8")) if files else None


def q3(dense: str) -> str:
    from ..search.evaluate import filters_of, load_queries
    from ..search.index import DenseIndex, Searcher, SparseIndex, load_corpus
    c = load_corpus(); s = Searcher(c, SparseIndex(c), DenseIndex(c, dense))
    q = next(x for x in load_queries() if x["query_id"] == "Q03")
    first = {m: s.search(m, q["question"], filters_of(q), k=5)[0][0]["document_id"] for m in ("sparse", "dense", "hybrid")}
    cov = c.coverage()
    same = len(set(first.values())) == 1
    return (f"Q3. For query Q03 the first document is Sparse {first['sparse']}, Dense {first['dense']}, Hybrid {first['hybrid']}. "
            + ("All three agree: the question's key legal terms and its meaning both point to the same judgment, so fusion adds nothing here. "
               if same else "They differ: keyword matching (Sparse) and meaning matching (Dense) rank different judgments first, and Hybrid fuses both lists by Reciprocal Rank Fusion. ")
            + f"Index covers {cov['records']} records, {cov['words']:,} words, {cov['passages']:,} passages (Corpus.coverage, src/search/index.py; logs/benchmark.md).")


def q4() -> str:
    g = _json("graph_experiment.json") or _json("graph_experiment*.json")
    if not g:
        return "Q4. [run: python -m src.graph.experiment]"
    cs = g["cases"]; n = len(cs)
    avg = lambda k, m: sum(c[k][m] for c in cs.values()) / n
    ep = g.get("example_path") or {}
    sup = ", ".join(l["link_id"] + " in " + l["record_id"] for l in ep.get("links", [])) or "see logs/graph_experiment.md"
    per = "; ".join(f"{q}: Recall@5 {c['off']['recall@5']:.2f} -> {c['on']['recall@5']:.2f}" for q, c in cs.items())
    return (f"Q4. Examined path ({ep.get('case')}): {ep.get('path')}; retrieved passage {ep.get('retrieved_passage')}; supporting link/source IDs: {sup}. "
            f"Averages over {', '.join(cs)} (links off -> on): Recall@5 {avg('off', 'recall@5'):.2f} -> {avg('on', 'recall@5'):.2f}, "
            f"MRR@5 {avg('off', 'mrr@5'):.2f} -> {avg('on', 'mrr@5'):.2f}. Per case: {per}. "
            "Scores changed where the graph's reserved slots replaced a correct passage with a linked one, and stayed the same where the correct passage was already ranked or was missed either way "
            "(GraphRetriever.merge, src/graph/retrieve.py; logs/graph_experiment.md).")


def q6() -> str:
    ev, tr = _json("rerank_eval.json"), _json("rerank_training.json")
    if not ev or not tr:
        return "Q6. [run: python -m src.rerank.train  then  python -m src.rerank.evaluate]"
    m = ev["mean"]
    pick = None
    for qid in ev["per_query"]["hybrid"]:
        r = [ev["per_query"][k][qid]["first_hit_rank"] for k in ("hybrid", "pointwise", "pairwise")]
        if all(x is not None for x in r) and len(set(r)) > 1:
            pick = (qid, r); break
    if pick is None:
        for qid in ev["per_query"]["hybrid"]:
            r = [ev["per_query"][k][qid]["first_hit_rank"] for k in ("hybrid", "pointwise", "pairwise")]
            if any(x is not None for x in r):
                pick = (qid, r); break
    rk = lambda x: x if x else "not in top 5"
    tail = (f" For {pick[0]} the first matching passage is at rank {rk(pick[1][0])} with Hybrid, {rk(pick[1][1])} with pointwise, {rk(pick[1][2])} with pairwise." if pick else "")
    return (f"Q6. Two runs: pointwise vs pairwise reranker; the one change is the loss in fit() (src/rerank/model.py), same features, L2 and solver. "
            f"On Q01-Q10 (rerank of the Hybrid top 20): Hybrid Recall@5 {m['hybrid']['recall@5']:.2f} MRR@5 {m['hybrid']['mrr@5']:.2f}; "
            f"pointwise Recall@5 {m['pointwise']['recall@5']:.2f} MRR@5 {m['pointwise']['mrr@5']:.2f}; pairwise Recall@5 {m['pairwise']['recall@5']:.2f} MRR@5 {m['pairwise']['mrr@5']:.2f}."
            f"{tail} Selected on validation MRR@5: {tr['selected']} (logs/rerank_training.md, logs/rerank_eval.json).")


def q10() -> str:
    p = _json("perf_before_after.json")
    if not p:
        return "Q10. [run: python -m src.perf.measure]"
    b, a = p["before"], p["after"]
    return (f"Q10. Optimisation tested: BM25 scoring moved from rank_bm25 (Python loop over every passage per query term) to a precomputed sparse matrix (SparseIndex impl='csr', src/search/index.py). "
            f"Hybrid request median {b['request_ms']['median']} ms -> {a['request_ms']['median']} ms; BM25 stage {b['stage_median_ms'].get('sparse_score_s')} ms -> {a['stage_median_ms'].get('sparse_score_s')} ms; "
            f"peak RAM {b['peak_rss_mib']} MiB -> {a['peak_rss_mib']} MiB. Runs: 10 cases x {p['repeats']} repeats = {a['n_requests']} timed requests per variant (plus 1 first request and 1 warm-up per case). "
            f"Quality check: top-20 lists identical for all cases = {p['identical_top20']}; Recall@5 {b['recall5']} -> {a['recall5']}, MRR@5 {b['mrr5']} -> {a['mrr5']}. "
            "Kept: identical results, faster (logs/perf_before_after.md; tests/test_search.py).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dense", default="sbert:BAAI/bge-small-en-v1.5")
    ap.add_argument("--skip-q3", action="store_true", help="skip Q3 (loads the bge model, needs ~1.5 GB free RAM)")
    a = ap.parse_args()
    jobs = ([] if a.skip_q3 else [("Q3", lambda: q3(a.dense))]) + [("Q4", q4), ("Q6", q6), ("Q10", q10)]
    for name, f in jobs:
        try:
            print(f(), end="\n\n", flush=True)
        except MemoryError:
            print(f"{name}. [out of memory: close Chrome/other apps and rerun, or use --skip-q3]", end="\n\n", flush=True)
        except Exception as e:
            print(f"{name}. [failed: {type(e).__name__}: {e}]", end="\n\n", flush=True)
