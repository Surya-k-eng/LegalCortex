"""Chunker tests.  Run from the project root:   python -m tests.test_chunker   (also works with pytest).
Needs only data/clean_corpus and data/evaluation -- no OCR, no PDFs."""
from __future__ import annotations

import json
import traceback
from pathlib import Path

from src.common.access import Vault
from src.common.db import connect
from src.corpus.chunker import (MAX_CHARS, MIN_CHARS, chunk_record, load_passages, read_corpus)

ROOT = Path(".")
_c: dict = {}


def corpus():
    if "recs" not in _c:
        _c["recs"] = read_corpus(ROOT / "data/clean_corpus/documents.jsonl")
        _c["chunks"] = {r["document_id"]: chunk_record(r) for r in _c["recs"]}
    return _c["recs"], _c["chunks"]


def test_exact_offsets_for_every_passage():
    recs, chunks = corpus()
    assert len(recs) == 244
    for r in recs:
        for p in chunks[r["document_id"]]:
            assert r["text"][p.char_start:p.char_end] == p.text, p.passage_id
            assert p.passage_id == f"{p.record_id}:{p.char_start}-{p.char_end}"
            assert p.text == p.text.strip() and p.char_end > p.char_start


def test_sizes_and_unique_ids():
    recs, chunks = corpus()
    allp = [p for ps in chunks.values() for p in ps]
    assert len({p.passage_id for p in allp}) == len(allp)
    assert max(len(p.text) for p in allp) <= MAX_CHARS
    small = [p for p in allp if len(p.text) < MIN_CHARS]
    assert len(small) / len(allp) < 0.01, len(small)          # tails only


def test_every_character_is_covered_and_order_is_monotonic():
    recs, chunks = corpus()
    for r in recs:
        ps, t = chunks[r["document_id"]], r["text"]
        assert all(a.char_start < b.char_start and a.char_end < b.char_end for a, b in zip(ps, ps[1:]))
        covered = bytearray(len(t))
        for p in ps:
            covered[p.char_start:p.char_end] = b"\x01" * (p.char_end - p.char_start)
        missing = [i for i, ch in enumerate(t) if not ch.isspace() and not covered[i]]
        assert not missing, (r["document_id"], missing[:5])     # no text silently dropped


def test_statute_passages_sit_on_one_page():
    recs, chunks = corpus()
    st = [r for r in recs if r["document_type"] == "statutory_extract"]
    assert len(st) == 3
    for r in st:
        for p in chunks[r["document_id"]]:
            seg = [m for m in r["page_map"] if m["page"] == p.pdf_page][0]
            assert p.source_type == "statute"
            assert seg["offset_start"] <= p.char_start and p.char_end <= seg["offset_end"], p.passage_id
    contract = [p for p in chunks["statute-contract-extract"] if p.pdf_page == 31]
    assert contract and all(9486 <= p.char_start and p.char_end <= 14157 for p in contract)
    judgments = [p for r in recs if r["document_type"] == "judgment" for p in chunks[r["document_id"]]]
    assert all(p.pdf_page is None and p.source_type == "judgment" for p in judgments)


def test_known_positive_passages_are_retrievable_as_whole():
    """Each reference span must be matched by at least one chunk under the SAME rule the evaluation uses
    (same document, overlap >= 50% of the smaller span) and never be spread over more than 3 overlapping chunks."""
    from src.search.evaluate import matches
    recs, chunks = corpus()
    n = 0
    for line in open(ROOT / "data/evaluation/retrieval_reference_passages.jsonl", encoding="utf8"):
        q = json.loads(line)
        for ref in q["relevant_passages"]:
            n += 1
            s, e = ref["offset_start"], ref["offset_end"]
            cs = chunks[ref["document_id"]]
            hit = [p for p in cs if matches({"document_id": p.record_id, "char_start": p.char_start,
                                             "char_end": p.char_end}, ref)]
            touching = [p for p in cs if min(e, p.char_end) > max(s, p.char_start)]
            assert hit and len(touching) <= 3, (q["query_id"], len(hit), len(touching))
    assert n == 11


def test_loader_fills_table_links_pdf_and_is_rerunnable():
    conn = connect(":memory:")
    conn.execute("INSERT INTO documents (doc_id, scope, sha256, filename, rel_path, doc_type, family_id, registered_at)"
                 " VALUES ('S-0003','shared','x','statute-contract_source_en.pdf',"
                 "'data\\raw_pdfs\\statute-contract_source_en.pdf','statute','S-0003','now')")
    conn.commit()
    r1 = load_passages(conn, ROOT / "data/clean_corpus/documents.jsonl")
    n = conn.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
    assert n == r1["passages"] and n > 6000
    rows = conn.execute("SELECT pdf_doc_id, pdf_page FROM passages WHERE record_id='statute-contract-extract'").fetchall()
    assert rows and all(x["pdf_doc_id"] == "S-0003" for x in rows) and {x["pdf_page"] for x in rows} == {29, 30, 31, 32}
    assert set(r1["unlinked_statutes"]) == {"statute-arbitration-extract", "statute-limitation-extract"}
    assert conn.execute("SELECT COUNT(*) FROM passages WHERE source_type='judgment' AND (pdf_doc_id IS NOT NULL OR pdf_page IS NOT NULL)").fetchone()[0] == 0
    load_passages(conn, ROOT / "data/clean_corpus/documents.jsonl")              # re-run: same result, no duplicates
    assert conn.execute("SELECT COUNT(*) FROM passages").fetchone()[0] == n
    # passages are public law: a client with nothing selected and a client's own vault see the same corpus
    assert Vault(conn, None).allowed_scopes == ("shared",)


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
