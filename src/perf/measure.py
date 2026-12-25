"""measure.py -- one change, measured fairly: BM25 scoring `rank_bm25` (before)  vs  precomputed sparse matrix (after).

  python -m src.perf.measure                       # dense = bge-small (your cached embeddings), 5 repeats
  python -m src.perf.measure --dense lsa           # no model download
  python -m src.perf.measure --repeats 10

Stated configuration: HYBRID search (BM25 + dense, Reciprocal Rank Fusion), top 20, filters of each case, over the full
corpus (all 244 records), the ten public cases Q01-Q10.  Each variant runs in its OWN process so memory is comparable.
Per case: 1 first request (reported separately), 1 discarded warm-up, then --repeats timed requests.
Cache use: the dense passage embeddings come from the on-disk cache in BOTH variants (building them is a one-time cost
unaffected by this change); query embeddings are not cached, so every request encodes its question.
Quality is scored with the same match rule as src/search/evaluate.py; the top-20 lists are also compared between variants.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHILD_MARK = "@@RESULT@@"


def _rss() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 2**20


def _peak() -> float:
    import psutil
    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):
        return info.peak_wset / 2**20
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 1024


def child(impl: str, dense: str, repeats: int) -> dict:
    from ..search.evaluate import filters_of, load_queries, load_refs, score_query
    from ..search.index import Corpus, DenseIndex, Searcher, SparseIndex
    from ..corpus.chunker import read_corpus
    out = {"impl": impl, "dense": dense, "rss_start_mib": round(_rss(), 1)}
    recs = read_corpus(); corpus = Corpus.build(recs)
    out["corpus"] = corpus.coverage(); out["rss_after_corpus_mib"] = round(_rss(), 1)
    t = time.perf_counter(); sparse = SparseIndex(corpus, impl); out["build_bm25_s"] = round(time.perf_counter() - t, 2)
    out["rss_after_bm25_mib"] = round(_rss(), 1)
    t = time.perf_counter(); d = DenseIndex(corpus, dense, use_cache=True); out["load_dense_s"] = round(time.perf_counter() - t, 2)
    out["dense_cache_hit"] = bool(getattr(d, "cache_hit", False)); out["rss_after_dense_mib"] = round(_rss(), 1)
    s = Searcher(corpus, sparse, d)
    queries, refs = load_queries(), load_refs()
    first, per_req, stages, quality, top20 = [], [], {}, {}, {}
    for q in queries:
        f = filters_of(q)
        t = time.perf_counter(); res, T = s.search("hybrid", q["question"], f, k=20); first.append(time.perf_counter() - t)
        s.search("hybrid", q["question"], f, k=20)                                       # warm-up, discarded
        for _ in range(repeats):
            t = time.perf_counter(); res, T = s.search("hybrid", q["question"], f, k=20); per_req.append(time.perf_counter() - t)
            for k_, v in T.items():
                stages.setdefault(k_, []).append(v)
        quality[q["query_id"]] = score_query(res, refs[q["query_id"]]); top20[q["query_id"]] = [r["passage_id"] for r in res]
    ms = lambda xs: {"mean": round(st.mean(xs) * 1000, 2), "median": round(st.median(xs) * 1000, 2),
                     "p95": round(sorted(xs)[int(0.95 * (len(xs) - 1))] * 1000, 2), "max": round(max(xs) * 1000, 2)}
    out.update(first_request_ms=ms(first), request_ms=ms(per_req), n_requests=len(per_req),
               stage_median_ms={k_: round(st.median(v) * 1000, 2) for k_, v in stages.items()},
               peak_rss_mib=round(_peak(), 1), rss_end_mib=round(_rss(), 1),
               recall5=round(st.mean(q["recall@5"] for q in quality.values()), 3),
               mrr5=round(st.mean(q["mrr@5"] for q in quality.values()), 3), top20=top20)
    return out


def hardware() -> dict:
    import psutil
    hw = {"os": platform.platform(), "cpu": platform.processor() or platform.machine(), "cores": os.cpu_count(),
          "ram_gib": round(psutil.virtual_memory().total / 2**30, 1), "python": platform.python_version(), "gpu": "none used (CPU only)"}
    try:
        import torch
        hw["torch"] = torch.__version__ + (" (CUDA available, not used)" if torch.cuda.is_available() else "")
    except Exception:
        pass
    return hw


def run(dense: str, repeats: int, logs=ROOT / "logs") -> dict:
    res = {}
    for impl in ("rank_bm25", "csr"):
        p = subprocess.run([sys.executable, "-m", "src.perf.measure", "--child", impl, "--dense", dense, "--repeats", str(repeats)],
                           capture_output=True, text=True, cwd=ROOT)
        line = next((l for l in p.stdout.splitlines() if l.startswith(CHILD_MARK)), None)
        if p.returncode or line is None:
            raise SystemExit(f"measurement of {impl} failed:\n{p.stderr[-2000:]}")
        res[impl] = json.loads(line[len(CHILD_MARK):])
    b, a = res["rank_bm25"], res["csr"]
    out = {"hardware": hardware(), "repeats": repeats, "before": b, "after": a,
           "identical_top20": b["top20"] == a["top20"],
           "differing_cases": [q for q in b["top20"] if b["top20"][q] != a["top20"][q]]}
    for r in (b, a):
        r.pop("top20")
    Path(logs).mkdir(exist_ok=True)
    (Path(logs) / "perf_before_after.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    (Path(logs) / "perf_before_after.md").write_text(report(out), encoding="utf8")
    return out


def report(o: dict) -> str:
    b, a, hw = o["before"], o["after"], o["hardware"]
    pct = lambda x, y: f"{(x - y) / x * 100:+.0f}%" if x else "n/a"
    L = ["# Before / after: one change to the search step", "",
         f"Hardware: {hw['os']}; {hw['cores']} cores; {hw['ram_gib']} GiB RAM; Python {hw['python']}; torch {hw.get('torch', '-')}; GPU: {hw['gpu']}.",
         f"Operation timed: **one Hybrid search request** (BM25 + dense + fusion, top 20, the case's filters) over the full corpus "
         f"({b['corpus']['records']} records, {b['corpus']['words']:,} words, {b['corpus']['passages']:,} passages), the ten public cases Q01-Q10; "
         f"dense model `{b['dense']}`.",
         f"Runs: per case 1 first request (cold, reported apart), 1 warm-up discarded, {o['repeats']} timed repeats -> {a['n_requests']} timed requests per variant. "
         "Each variant ran in its own process. Dense passage embeddings came from the on-disk cache in both; question embeddings are not cached.",
         "", "**Change:** BM25 scoring moved from `rank_bm25` (loops over every passage in Python for each query term) to a sparse matrix of "
         "precomputed term weights (the same formula; only a query's own terms are touched).", "",
         "| measure | before (rank_bm25) | after (sparse matrix) | saved (positive = better, negative = worse) |", "|---|---|---|---|",
         f"| Hybrid request, median (ms) | {b['request_ms']['median']} | {a['request_ms']['median']} | {pct(b['request_ms']['median'], a['request_ms']['median'])} |",
         f"| Hybrid request, mean (ms) | {b['request_ms']['mean']} | {a['request_ms']['mean']} | {pct(b['request_ms']['mean'], a['request_ms']['mean'])} |",
         f"| Hybrid request, 95th percentile (ms) | {b['request_ms']['p95']} | {a['request_ms']['p95']} | {pct(b['request_ms']['p95'], a['request_ms']['p95'])} |",
         f"| first request per case, median (ms) | {b['first_request_ms']['median']} | {a['first_request_ms']['median']} | {pct(b['first_request_ms']['median'], a['first_request_ms']['median'])} |",
         f"| BM25 scoring stage, median (ms) | {b['stage_median_ms'].get('sparse_score_s')} | {a['stage_median_ms'].get('sparse_score_s')} | {pct(b['stage_median_ms'].get('sparse_score_s', 0), a['stage_median_ms'].get('sparse_score_s', 0))} |",
         f"| dense query-encode stage, median (ms) | {b['stage_median_ms'].get('dense_encode_s')} | {a['stage_median_ms'].get('dense_encode_s')} | (unchanged by design) |",
         f"| BM25 index build (s, once at start-up) | {b['build_bm25_s']} | {a['build_bm25_s']} | {pct(b['build_bm25_s'], a['build_bm25_s'])} |",
         f"| process RAM after loading all indexes (MiB) | {b['rss_after_dense_mib']} | {a['rss_after_dense_mib']} | {pct(b['rss_after_dense_mib'], a['rss_after_dense_mib'])} |",
         f"| peak process RAM (MiB) | {b['peak_rss_mib']} | {a['peak_rss_mib']} | {pct(b['peak_rss_mib'], a['peak_rss_mib'])} |",
         f"| Recall@5 (Q01-Q10) | {b['recall5']} | {a['recall5']} | |", f"| MRR@5 (Q01-Q10) | {b['mrr5']} | {a['mrr5']} | |", "",
         f"Top-20 result lists identical for all ten cases: **{o['identical_top20']}**" + (f" (differences in {o['differing_cases']})" if o["differing_cases"] else "") + ".", "",
         "Reading the table: quality cannot change because the scores are the same numbers (to 1e-9, tested). Only the BM25 part of a request gets faster; "
         "the dense query encoding, fusion and passage loading are untouched, so the whole request improves by less than the BM25 stage does. "
         "RAM is not expected to fall: both variants still keep every tokenised passage in memory (and the dense matrix dominates); any difference is the "
         "BM25 structure itself, and a rise would be the cost of the stored weight matrix."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", default="sbert:BAAI/bge-small-en-v1.5"); ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--child", choices=["rank_bm25", "csr"])
    a = ap.parse_args()
    if a.child:
        print(CHILD_MARK + json.dumps(child(a.child, a.dense, a.repeats)))
    else:
        print(report(run(a.dense, a.repeats)))
