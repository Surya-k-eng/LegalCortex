"""experiment.py -- graph OFF vs ON for three cases (Q09, Q01, Q02), same method / questions / filters.

    python -m src.graph.experiment                       # hybrid, dense = bge-small (uses your cached embeddings)
    python -m src.graph.experiment --dense lsa --method sparse

Writes logs/graph_experiment.md and .json.  Score = the Task-2 Recall@5 and MRR@5 from src/search/evaluate.py with the
same match rule.  Graph-ON uses the fixed merge rule in retrieve.py (usual 1-3 + up to 2 graph passages).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..corpus.chunker import read_corpus
from ..search.evaluate import filters_of, load_queries, load_refs, matches, score_query
from ..search.index import DEFAULT_DENSE, Corpus, DenseIndex, Searcher, SparseIndex
from .build import build, summarize
from .retrieve import GraphRetriever, search_with_graph

ROOT = Path(__file__).resolve().parents[2]
CASES = ["Q09", "Q01", "Q02"]


def run(dense: str, method: str, cases=CASES) -> dict:
    recs = read_corpus()
    corpus = Corpus.build(recs)
    searcher = Searcher(corpus, SparseIndex(corpus), DenseIndex(corpus, dense, use_cache=True))
    G, links, report = build(recs)
    gr = GraphRetriever(corpus, G, links)
    qs = {q["query_id"]: q for q in load_queries()}
    refs = load_refs()
    titles = {r["document_id"]: r["title"] for r in recs}
    out = {"dense": dense, "method": method, "graph": summarize(G, links, report), "cases": {}}
    for qid in cases:
        q, f = qs[qid], filters_of(qs[qid])
        off = search_with_graph(searcher, gr, method, q["question"], f, use_graph=False)
        on = search_with_graph(searcher, gr, method, q["question"], f, use_graph=True)
        s_off, s_on = score_query(off["results"], refs[qid]), score_query(on["results"], refs[qid])
        g = on["graph"]
        out["cases"][qid] = {
            "question": q["question"], "filters": f,
            "off": s_off, "on": s_on,
            "top5_off": [(r["passage_id"], titles[r["document_id"]][:40]) for r in off["results"][:5]],
            "top5_on": [(r["passage_id"], titles[r["document_id"]][:40], r["source"], r.get("hop")) for r in on["results"][:5]],
            "graph_candidates": [{"passage_id": corpus.pid[c["idx"]], "hop": c["hop"], "seed_rank": c["seed_rank"],
                                  "path": c["path"], "via_links": c["via"],
                                  "matches_reference": any(matches({"document_id": corpus.record_id[c["idx"]],
                                                                    "char_start": int(corpus.start[c["idx"]]),
                                                                    "char_end": int(corpus.end[c["idx"]])}, r) for r in refs[qid])}
                                 for c in g["candidates"][:8]],
            "graph_used_in_top5": [r["passage_id"] for r in on["results"][:5] if r["source"] == "graph"],
            "dropped_by_filters": _count(g["dropped"]),
        }
    out["example_path"] = _example_path(out, links, recs)
    out["ambiguity"] = {"ambiguous_case_mentions": len(report["ambiguous_case_mentions"]),
                        "ambiguous_section_mentions": len(report["ambiguous_sections"]),
                        "ambiguous_case_examples": report["ambiguous_case_mentions"][:3],
                        "sections_without_supplied_statute_text": [s for s in report["unlinked_sections"] if "Contract" in s]}
    return out


def _count(dropped):
    c = {}
    for d in dropped:
        c[d["reason"]] = c.get(d["reason"], 0) + 1
    return c


def _example_path(out, links, recs):
    by = {l["link_id"]: l for l in links}
    for qid, c in out["cases"].items():
        for g in c["graph_candidates"]:
            if g["hop"] in ("section->statute", "cited_by", "cites", "co-mention"):
                return {"case": qid, "path": g["path"], "retrieved_passage": g["passage_id"],
                        "links": [{"link_id": i, "type": by[i]["type"], "record_id": by[i]["record_id"],
                                   "char_start": by[i]["char_start"], "char_end": by[i]["char_end"],
                                   "support": by[i]["text"][:400]} for i in g["via_links"]]}
    return None


def report(res: dict) -> str:
    L = [f"# Graph experiment -- method: {res['method']}, dense: {res['dense']}", "",
         f"Graph: {res['graph']['nodes']} nodes, {res['graph']['links']} links {res['graph']['links_by_type']} "
         f"from 11 public records (see src/graph/records.json).", "",
         "| case | graph | Recall@5 | MRR@5 | first hit rank | doc Recall@5 | doc MRR@5 |", "|---|---|---|---|---|---|---|"]
    for qid, c in res["cases"].items():
        for k in ("off", "on"):
            s = c[k]
            L.append(f"| {qid} | {k.upper()} | {s['recall@5']:.2f} | {s['mrr@5']:.2f} | {s['first_hit_rank'] or '-'} | "
                     f"{s['doc_recall@5']:.2f} | {s['doc_mrr@5']:.2f} |")
    for qid, c in res["cases"].items():
        L += ["", f"## {qid}: {c['question']}", f"filters: {c['filters'] or 'none'}",
              "graph OFF top-5: " + "; ".join(f"{p[0]} ({p[1]})" for p in c["top5_off"]),
              "graph ON  top-5: " + "; ".join(f"{p[0]} ({p[1]}){' <graph:' + p[3] + '>' if p[2] == 'graph' else ''}" for p in c["top5_on"]),
              f"graph passages offered (first 8): {len(c['graph_candidates'])}; used in top-5: {len(c['graph_used_in_top5'])}",
              f"dropped by filters: {c['dropped_by_filters'] or 'none'}"]
    if res["example_path"]:
        p = res["example_path"]
        L += ["", f"## Example path examined ({p['case']})", p["path"], f"retrieved passage: {p['retrieved_passage']}"]
        L += [f"- {l['link_id']} {l['type']} in {l['record_id']} [{l['char_start']}-{l['char_end']}]: \"{l['support'][:200]}\"" for l in p["links"]]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", default=DEFAULT_DENSE)
    ap.add_argument("--method", default="hybrid", choices=["sparse", "dense", "hybrid"])
    ap.add_argument("--out", default=str(ROOT / "logs" / "graph_experiment"))
    a = ap.parse_args()
    res = run(a.dense, a.method)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".json").write_text(json.dumps(res, indent=2), encoding="utf8")
    md = report(res); Path(a.out + ".md").write_text(md, encoding="utf8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
