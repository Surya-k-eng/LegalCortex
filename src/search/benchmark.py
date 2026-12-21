"""benchmark.py -- build all indexes, time every stage, score Q01-Q10, write logs/benchmark.json + .md

    python -m src.search.benchmark                                   # bge-small dense (needs model download once)
    python -m src.search.benchmark --dense sbert:sentence-transformers/all-MiniLM-L6-v2
    python -m src.search.benchmark --dense lsa                       # no download
    python -m src.search.benchmark --repeats 10 --no-cache           # force a COLD dense build

What is timed (all wall-clock, time.perf_counter):
  setup stages : read_corpus, chunk, build_bm25, dense build (or cache load), cache save
  per query    : filter, sparse (score + rank), dense (query-encode + score/rank), hybrid fusion, totals
Every query is run `warmup` time(s) (discarded) then `repeats` times; we report mean / median / p95 / max.
Memory: current RSS after each stage and the process PEAK RSS at the end (one process, CPU only).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics as st
import sys
import time
from pathlib import Path

from ..corpus.chunker import DEFAULT_CORPUS, read_corpus
from .evaluate import evaluate, filters_of, load_queries, table
from .index import DEFAULT_DENSE, Corpus, DenseIndex, Searcher, SparseIndex

ROOT = Path(__file__).resolve().parents[2]


def rss_mib() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 2**20


def peak_rss_mib() -> float:
    try:
        import psutil
        info = psutil.Process().memory_info()
        if hasattr(info, "peak_wset"):                      # Windows
            return info.peak_wset / 2**20
    except Exception:
        pass
    import resource                                          # Linux (KiB) / macOS (bytes)
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024 if sys.platform != "darwin" else r / 2**20


def hardware() -> dict:
    import psutil
    cpu = platform.processor() or ""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip(); break
    except OSError:
        pass
    info = {"os": platform.platform(), "cpu": cpu, "logical_cores": os.cpu_count(),
            "ram_total_gib": round(psutil.virtual_memory().total / 2**30, 1), "python": platform.python_version(),
            "gpu_used": False}
    try:
        import torch
        info["torch"] = torch.__version__; info["torch_threads"] = torch.get_num_threads()
        info["gpu_available"] = bool(torch.cuda.is_available())
    except Exception:
        pass
    return info


def stats_ms(xs: list[float]) -> dict:
    xs = sorted(x * 1000 for x in xs)
    p95 = xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))]
    return {"n": len(xs), "mean_ms": round(st.mean(xs), 2), "median_ms": round(st.median(xs), 2),
            "p95_ms": round(p95, 2), "max_ms": round(xs[-1], 2)}


def run(dense_backend: str, repeats: int, warmup: int, use_cache: bool, corpus_path=DEFAULT_CORPUS, pool: int = 100) -> dict:
    setup, mem = {}, {"start_mib": round(rss_mib(), 1)}

    t = time.perf_counter(); records = read_corpus(corpus_path); setup["read_corpus_s"] = time.perf_counter() - t
    mem["after_read_corpus_mib"] = round(rss_mib(), 1)
    t = time.perf_counter(); corpus = Corpus.build(records); setup["chunk_s"] = time.perf_counter() - t
    mem["after_chunk_mib"] = round(rss_mib(), 1)
    t = time.perf_counter(); sparse = SparseIndex(corpus); setup["build_bm25_s"] = time.perf_counter() - t
    mem["after_bm25_mib"] = round(rss_mib(), 1)
    dense = DenseIndex(corpus, dense_backend, use_cache=use_cache)
    setup.update({f"dense_{k}": v for k, v in dense.timings.items()})
    mem["after_dense_mib"] = round(rss_mib(), 1)
    searcher = Searcher(corpus, sparse, dense)

    queries = load_queries()
    t = time.perf_counter(); dense.encode_query("warm up the query encoder"); setup["dense_model_first_query_load_s"] = time.perf_counter() - t

    stage_times: dict[str, dict[str, list[float]]] = {m: {} for m in ("sparse", "dense", "hybrid")}
    for m in stage_times:
        for q in queries:
            f = filters_of(q)
            for _ in range(warmup):
                searcher.search(m, q["question"], f, k=20, pool=pool)
            for _ in range(repeats):
                _, T = searcher.search(m, q["question"], f, k=20, pool=pool)
                for k, v in T.items():
                    stage_times[m].setdefault(k, []).append(v)
    latency = {m: {k: stats_ms(v) for k, v in d.items()} for m, d in stage_times.items()}
    mem["after_queries_mib"] = round(rss_mib(), 1)
    mem["peak_rss_mib"] = round(peak_rss_mib(), 1)

    ev = evaluate(searcher, pool=pool)
    dense_build = dense.timings.get("build_s")
    return {
        "dense_backend": dense_backend, "cache_hit": dense.cache_hit, "use_cache": use_cache,
        "coverage": corpus.coverage(), "dense_dim": dense.dim,
        "run_counts": {"queries": len(queries), "warmup_per_query": warmup, "repeats_per_query": repeats,
                       "timed_searches_per_method": len(queries) * repeats, "setup_runs": 1},
        "setup_s": {k: round(v, 3) for k, v in setup.items()},
        "dense_passages_per_s": round(len(corpus) / dense_build, 1) if dense_build else None,
        "latency_ms": latency, "memory_mib": mem, "hardware": hardware(), "evaluation": ev,
        "notes": ["Single process, CPU only, no GPU.", "Per-query latency excludes one-time setup; the first query also loads "
                  "the dense model (dense_model_first_query_load_s).",
                  "Cache: dense embeddings are saved under storage/indexes; a cache hit skips the build."],
    }


def report(res: dict) -> str:
    c, s, L, M = res["coverage"], res["setup_s"], res["latency_ms"], res["memory_mib"]
    out = [f"# Search benchmark -- dense backend: {res['dense_backend']} (dim {res['dense_dim']})", "",
           f"Coverage: {c['records']} records / {c['words']:,} words -> {c['passages']} passages in every index.",
           f"Hardware: {res['hardware']['cpu']} | {res['hardware']['logical_cores']} logical cores | "
           f"{res['hardware']['ram_total_gib']} GiB RAM | python {res['hardware']['python']} | "
           f"torch {res['hardware'].get('torch', 'n/a')} | GPU used: no",
           f"Runs: {res['run_counts']['timed_searches_per_method']} timed searches per method "
           f"({res['run_counts']['queries']} queries x {res['run_counts']['repeats_per_query']} repeats, "
           f"{res['run_counts']['warmup_per_query']} warm-up discarded). Dense cache hit: {res['cache_hit']}.", "",
           "## Setup (one-time)", "| step | seconds |", "|---|---|"]
    out += [f"| {k[:-2]} | {v} |" for k, v in s.items()]
    if res["dense_passages_per_s"]:
        out.append(f"\nDense build speed: {res['dense_passages_per_s']} passages/second.")
    out += ["", "## Query latency (ms) -- per stage", "| method | stage | mean | median | p95 | max |", "|---|---|---|---|---|---|"]
    for m, d in L.items():
        for k, v in d.items():
            out.append(f"| {m} | {k[:-2]} | {v['mean_ms']} | {v['median_ms']} | {v['p95_ms']} | {v['max_ms']} |")
    out += ["", "## Memory (RSS, MiB)", "| point | MiB |", "|---|---|"] + [f"| {k[:-4]} | {v} |" for k, v in M.items()]
    out += ["", "## Quality (Recall@5 / MRR@5, 10 cases)", table(res["evaluation"])]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark Sparse / Dense / Hybrid search.")
    ap.add_argument("--dense", default=DEFAULT_DENSE, help="'sbert:<model>' or 'lsa'")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--no-cache", action="store_true", help="ignore/skip the dense cache (cold build)")
    ap.add_argument("--pool", type=int, default=100, help="candidates taken from each list before fusion")
    ap.add_argument("--out", default=str(ROOT / "logs" / "benchmark"))
    a = ap.parse_args()
    res = run(a.dense, a.repeats, a.warmup, not a.no_cache, pool=a.pool)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".json").write_text(json.dumps(res, indent=2), encoding="utf8")
    md = report(res)
    Path(a.out + ".md").write_text(md, encoding="utf8")
    print(md)
    print(f"\nwrote {a.out}.json and {a.out}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
