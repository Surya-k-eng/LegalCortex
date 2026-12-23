"""Graph tests.  Run from the project root:   python -m tests.test_graph   (uses the no-download 'lsa' dense backend)."""
from __future__ import annotations

import json
import traceback

from src.corpus.chunker import read_corpus
from src.graph.build import build, load_selection, summarize
from src.graph.retrieve import GraphRetriever, search_with_graph
from src.search.evaluate import filters_of, load_queries
from src.search.index import Corpus, DenseIndex, Searcher, SparseIndex

_c: dict = {}


def env():
    if "e" not in _c:
        recs = read_corpus()
        G, links, rep = build(recs)
        corpus = Corpus.build(recs)
        s = Searcher(corpus, SparseIndex(corpus), DenseIndex(corpus, "lsa"))
        _c["e"] = dict(recs={r["document_id"]: r for r in recs}, G=G, links=links, rep=rep, corpus=corpus,
                       s=s, gr=GraphRetriever(corpus, G, links), qs={q["query_id"]: q for q in load_queries()})
    return _c["e"]


def test_selection_is_11_public_records_and_no_private_files():
    e = env(); sel = [x["id"] for x in load_selection()]
    assert len(sel) == 11 and all(i in e["recs"] for i in sel)
    assert not any("matter" in n or "client" in n for n in e["G"].nodes)
    assert {l["record_id"] for l in e["links"]} <= set(sel)


def test_every_link_has_its_exact_supporting_text():
    e = env()
    assert len(e["links"]) > 100
    for l in e["links"]:
        t = e["recs"][l["record_id"]]["text"]
        assert t[l["char_start"]:l["char_end"]] == l["text"] and l["text"].strip()


def test_section_74_path_judgment_to_section_to_statute_page():
    e = env(); node = "section:Indian Contract Act, 1872 s.74"
    d = [l for l in e["links"] if l["type"] == "defined_in" and l["src"] == node]
    assert len(d) == 1 and d[0]["record_id"] == "statute-contract-extract"
    assert d[0]["text"].startswith("74. Compensation for breach of contract where penalty")
    pm = [p for p in e["recs"]["statute-contract-extract"]["page_map"] if p["page"] == 31][0]
    assert pm["offset_start"] <= d[0]["char_start"] < pm["offset_end"]
    assert any(l["type"] == "mentions" and l["dst"] == node and l["record_id"] == "sc-796c056cd27c4167" for l in e["links"])


def test_similar_names_are_kept_apart():
    e = env(); G = e["G"]
    fam = lambda r: f"case:{e['recs'][r]['case_family_id']}"
    assert fam("sc-7e4e483983b04ca5") == fam("sc-26aa2adfaf277f30")                 # two copies of Maula Bux = ONE case
    assert fam("sc-2438a5933b0f5db1") != fam("sc-74f1b1c23655d62b")                 # ONGC v Saw Pipes != State of Gujarat v Saw Pipes
    assert not any(l["type"] == "cites" and re_short(l["cited_name"]) for l in e["links"])
    assert any(a["short_name"] == "Saw Pipes" and len(a["could_be"]) == 2 for a in e["rep"]["ambiguous_case_mentions"])
    names = {n for n in G.nodes}
    assert "section:Transfer of Property Act s.54" in names and not any(n.startswith("section:Property Act") for n in names)


def re_short(name: str) -> bool:
    import re
    return not re.search(r"\sv(?:s|ersus)?\.?\s", name, re.I)                       # a cites link needs BOTH party names


def test_unresolved_act_is_not_linked_and_section_without_extract_text_is_reported():
    e = env()
    assert e["rep"]["ambiguous_sections"], "sections with no Act next to them must be recorded, not linked"
    assert "section:Indian Contract Act, 1872 s.56" in e["rep"]["unlinked_sections"]     # Satyabrata: no s.56 in the extract
    assert not any(l["dst"] == "section:Act s.45" for l in e["links"])


def test_graph_never_bypasses_filters():
    e = env()
    for qid in ("Q01", "Q02"):
        q = e["qs"][qid]; f = filters_of(q)
        r = search_with_graph(e["s"], e["gr"], "hybrid", q["question"], f, use_graph=True)
        recs = e["recs"]
        for x in r["results"]:
            assert recs[x["document_id"]]["court"] == "Supreme Court of India" and recs[x["document_id"]]["decision_date"] <= "2005-12-31"
        reasons = " ".join(r["graph"]["dropped"][i]["reason"] for i in range(len(r["graph"]["dropped"])))
        assert "date filter: decided 2015-01-09" in reasons                              # Kailash Nath (2015) was reachable but hidden
        assert "court metadata missing" in reasons                                       # statute has no court -> excluded, reported


def test_q09_statute_is_not_excluded_by_missing_court_or_date():
    e = env(); q = e["qs"]["Q09"]
    r = search_with_graph(e["s"], e["gr"], "hybrid", q["question"], filters_of(q), use_graph=True)
    assert r["results"] and all(x["document_id"].startswith("statute-") for x in r["results"])


def test_graph_on_keeps_usual_top3_and_labels_graph_passages_with_links():
    e = env(); q = e["qs"]["Q01"]; f = filters_of(q)
    off = search_with_graph(e["s"], e["gr"], "hybrid", q["question"], f, use_graph=False)["results"]
    on = search_with_graph(e["s"], e["gr"], "hybrid", q["question"], f, use_graph=True)["results"]
    assert [x["passage_id"] for x in on[:3]] == [x["passage_id"] for x in off[:3]]
    g = [x for x in on[:5] if x["source"] == "graph"]
    assert 1 <= len(g) <= 2
    for x in g:
        assert x["via_links"] and all(i in e["gr"].by_id for i in x["via_links"]) and x["path"]


def test_graph_off_is_identical_to_usual_search():
    e = env(); q = e["qs"]["Q03"]; f = filters_of(q)
    plain, _ = e["s"].search("hybrid", q["question"], f, k=20, pool=100)
    off = search_with_graph(e["s"], e["gr"], "hybrid", q["question"], f, use_graph=False)["results"]
    assert [x["passage_id"] for x in off] == [x["passage_id"] for x in plain]


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn(); print(f"PASS  {name}")
        except Exception:
            failed += 1; print(f"FAIL  {name}"); traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
