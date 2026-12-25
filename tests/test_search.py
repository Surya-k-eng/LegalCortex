"""Search tests (BM25 / dense / hybrid / filters / scoring).  Run:  python -m tests.test_search
Uses the model-free 'lsa' dense backend so it needs no download."""
from __future__ import annotations

import traceback

from src.search.evaluate import evaluate, filters_of, load_queries, load_refs, matches, score_query
from src.search.index import Corpus, DenseIndex, Searcher, SparseIndex, load_corpus, rrf, tokenize

_c: dict = {}


def S():
    if "s" not in _c:
        corpus = load_corpus()
        _c["s"] = Searcher(corpus, SparseIndex(corpus), DenseIndex(corpus, "lsa", use_cache=False))
    return _c["s"]


def test_all_244_records_and_words_are_indexed():
    cov = S().corpus.coverage()
    assert cov["records"] == 244 and cov["words"] == 1_000_000
    assert len(S().sparse.tokens) == len(S().corpus) == S().dense.emb.shape[0]     # same passages in both indexes


def test_rrf_math_and_tiebreak():
    out = dict(rrf([[10, 20, 30], [20, 10, 40]], k=60))
    assert abs(out[10] - (1 / 61 + 1 / 62)) < 1e-12 and abs(out[20] - (1 / 62 + 1 / 61)) < 1e-12
    assert out[30] == 1 / 63 and out[40] == 1 / 63
    assert rrf([[1, 2], [2, 1]])[0][0] == 1                      # equal scores -> lower index first (deterministic)


def test_filters_applied_before_ranking():
    s = S(); qs = {q["query_id"]: q for q in load_queries()}
    for m in ("sparse", "dense", "hybrid"):
        res, _ = s.search(m, qs["Q01"]["question"], filters_of(qs["Q01"]), k=20)
        assert len(res) == 20
        ids = {r["document_id"] for r in res}
        recs = {r["document_id"]: r for r in s.corpus.records}
        assert all(recs[i]["court"] == "Supreme Court of India" and recs[i]["decision_date"] <= "2005-12-31" for i in ids)
        res9, _ = s.search(m, qs["Q09"]["question"], filters_of(qs["Q09"]), k=20)
        assert {r["document_id"] for r in res9} <= {"statute-contract-extract", "statute-arbitration-extract",
                                                     "statute-limitation-extract"}


def test_missing_metadata_is_reported_not_hidden():
    rep = S().corpus.filter_report({"court": "Supreme Court of India", "decision_date_to": "2005-12-31"})
    assert set(rep["records_excluded_missing_metadata"]) == {"statute-arbitration-extract", "statute-contract-extract",
                                                             "statute-limitation-extract"}
    assert rep["passages_searchable"] < rep["passages_total"]


def test_misleading_word_match_example_exists():
    """'Section 74' word-matches judgments about other Acts; BM25 alone cannot tell them apart (documented limitation)."""
    toks = tokenize("Section 74 of the Indian Contract Act")
    assert "74" in toks and "section" in toks


def test_match_rule_requires_more_than_tiny_overlap():
    ref = {"document_id": "d", "offset_start": 1000, "offset_end": 2000}
    p = lambda a, b, d="d": {"document_id": d, "char_start": a, "char_end": b}
    assert matches(p(1000, 1900), ref) and matches(p(500, 1600), ref)
    assert not matches(p(1950, 3000), ref)                      # 50 chars of overlap: tiny
    assert not matches(p(1000, 2000, "other"), ref)             # wrong document
    assert score_query([p(0, 10), p(1000, 1900)], [ref])["mrr@5"] == 0.5


def test_each_reference_counted_once_in_recall():
    refs = [{"document_id": "d", "offset_start": 0, "offset_end": 100},
            {"document_id": "d", "offset_start": 5000, "offset_end": 5100}]
    res = [{"document_id": "d", "char_start": 0, "char_end": 100}, {"document_id": "d", "char_start": 10, "char_end": 90}]
    assert score_query(res, refs)["recall@5"] == 0.5


def test_evaluation_runs_on_all_ten_cases_and_is_sane():
    ev = evaluate(S())
    for m in ("sparse", "dense", "hybrid"):
        assert len(ev[m]["per_query"]) == 10
        assert all(0 <= v <= 1 for v in ev[m]["mean"].values())
    assert ev["sparse"]["per_query"]["Q09"]["recall@5"] == 1.0   # the statute question is found by word match
    assert ev["hybrid"]["mean"]["doc_recall@5"] >= 0.9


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


def test_csr_bm25_matches_rank_bm25_scores_and_top_results():
    import numpy as np
    from src.search.evaluate import load_queries
    S0 = S()
    ref = SparseIndex(S0.corpus, "rank_bm25")
    for q in load_queries():
        a, b = ref.scores(q["question"]), S0.sparse.scores(q["question"])
        assert np.abs(a - b).max() < 1e-9
        assert list(np.argsort(-a, kind="stable")[:20]) == list(np.argsort(-b, kind="stable")[:20])
