"""Foundation tests: IDs, duplicates, versions, and CLIENT SEPARATION.

Run from the project root (needs data/ and Tesseract installed):
    python -m tests.test_foundation
(also works with pytest).  Builds a throw-away in-memory database.
"""
from __future__ import annotations

import shutil
import tempfile
import traceback
from pathlib import Path

from src.common.access import AccessDenied, NotFound, Vault
from src.common.db import connect
from src.ingest.register import load_required, register_pdf

CANARY = "A-CEDAR-741"        # unique string that lives only in Client A's files
ROOT = Path(".")
_cache: dict = {}


def loaded():
    """Load the required files once and share the database between tests."""
    if "conn" not in _cache:
        conn = connect(":memory:")
        _cache["conn"] = conn
        _cache["results"] = load_required(conn, ROOT)
    return _cache["conn"], _cache["results"]


def _ids(conn):
    return {r["filename"]: r["doc_id"] for r in conn.execute("SELECT filename, doc_id FROM documents")}


def test_ids_and_counts():
    conn, _ = loaded()
    ids = _ids(conn)
    assert len(ids) == 9, ids
    assert ids["petition.pdf"].startswith("A-") and ids["response.pdf"].startswith("B-")
    assert ids["statute_contract_source_hi.pdf"].startswith("S-")
    assert len({v for v in ids.values()}) == 9          # all IDs unique


def test_duplicate_detected_by_bytes_not_name():
    conn, results = loaded()
    dup = [r for r in results if r.filename == "statute_contract_source_hi_duplicate.pdf"][0]
    assert dup.status == "duplicate"
    assert dup.doc_id == _ids(conn)["statute_contract_source_hi.pdf"]
    n = conn.execute("SELECT COUNT(*) FROM document_aliases WHERE filename=?",
                     ("statute_contract_source_hi_duplicate.pdf",)).fetchone()[0]
    assert n == 1
    assert conn.execute("SELECT COUNT(*) FROM documents WHERE sha256=?",
                        (conn.execute("SELECT sha256 FROM documents WHERE doc_id=?", (dup.doc_id,)).fetchone()[0],)
                        ).fetchone()[0] == 1          # still ONE document row


def test_client_visibility_rules():
    conn, _ = loaded()
    ids = _ids(conn)
    a, b, nobody = Vault(conn, "A"), Vault(conn, "B"), Vault(conn, None)
    a.get_document(ids["petition.pdf"]); a.get_document(ids["statute-contract_source_en.pdf"])
    b.get_document(ids["response.pdf"]); b.get_document(ids["statute-contract_source_en.pdf"])
    nobody.get_document(ids["statute-contract_source_en.pdf"])
    for vault, doc in ((b, "petition.pdf"), (b, "response_v1.pdf"), (a, "response.pdf"),
                       (a, "private_note.pdf"), (nobody, "petition.pdf"), (nobody, "response.pdf")):
        for call in (vault.get_document, lambda d, v=vault: v.get_page(d, 1),
                     lambda d, v=vault: v.get_spans(d), lambda d, v=vault: v.resolve_citation(d, 1)):
            try:
                call(ids[doc]); raise AssertionError(f"LEAK: {vault.client} read {doc}")
            except AccessDenied:
                pass
    assert {d["scope"] for d in b.list_documents(include_superseded=True)} == {"shared", "client_B"}
    assert {d["scope"] for d in nobody.list_documents(include_superseded=True)} == {"shared"}


def test_canary_never_reaches_client_b():
    conn, _ = loaded()
    assert CANARY in Vault(conn, "A").visible_text(), "canary missing from A's own files"
    assert CANARY not in Vault(conn, "B").visible_text(), "A's private string leaked to B"
    assert CANARY not in Vault(conn, None).visible_text()


def test_versions_and_old_citations():
    conn, _ = loaded()
    ids = _ids(conn)
    v1, v2 = ids["response_v1.pdf"], ids["response_v2.pdf"]
    a = Vault(conn, "A")
    d1, d2 = a.get_document(v1), a.get_document(v2)
    assert d1["superseded_by"] == v2 and d2["supersedes"] == v1
    assert (d1["version"], d2["version"]) == (1, 2) and d1["family_id"] == d2["family_id"]
    cur = [d["doc_id"] for d in a.list_documents()]
    assert v2 in cur and v1 not in cur                       # default list = current only
    assert v1 in [d["doc_id"] for d in a.list_documents(include_superseded=True)]
    old = a.resolve_citation(v1, 1)                          # old link still opens ORIGINAL text
    assert old["is_current"] is False and old["newer"]["doc_id"] == v2
    assert old["notice"] and "newer copy" in old["notice"].lower()
    assert old["page"]["text"] == a.get_page(v1, 1)["text"]
    assert old["page"]["text"] != a.get_page(v2, 1)["text"]  # v1 text was not overwritten
    assert a.resolve_citation(v2, 1)["is_current"] is True
    assert a.current_version(v1)["doc_id"] == v2


def test_same_bytes_in_two_scopes_stay_separate():
    conn = connect(":memory:")
    tmp = Path(tempfile.mkdtemp())
    try:
        copy = tmp / "copy_of_petition.pdf"
        shutil.copy(ROOT / "data/matters/matter-a/petition.pdf", copy)
        ra = register_pdf(conn, ROOT / "data/matters/matter-a/petition.pdf", scope="client_A",
                          doc_type="petition", pages=(1,), language="en")
        rb = register_pdf(conn, copy, scope="client_B", doc_type="petition", pages=(1,), language="en")
        assert ra.status == rb.status == "registered" and ra.doc_id != rb.doc_id
        assert ra.doc_id.startswith("A-") and rb.doc_id.startswith("B-")
        # re-upload inside the same client IS a duplicate
        again = register_pdf(conn, copy, scope="client_B", doc_type="petition", pages=(1,), language="en")
        assert again.status == "duplicate" and again.doc_id == rb.doc_id
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_cached_outputs_are_scoped():
    conn, _ = loaded()
    ids = _ids(conn)
    a, b, nobody = Vault(conn, "A"), Vault(conn, "B"), Vault(conn, None)
    a.save_artifact("minutes", "meeting-1", {"items": ["secret A minutes"]}, [ids["petition.pdf"]])
    b.save_artifact("minutes", "meeting-1", {"items": ["B minutes"]})      # same key, other client
    assert a.get_artifact("minutes", "meeting-1") == {"items": ["secret A minutes"]}
    assert b.get_artifact("minutes", "meeting-1") == {"items": ["B minutes"]}
    assert nobody.get_artifact("minutes", "meeting-1") is None
    try:
        b.save_artifact("minutes", "x", {}, [ids["petition.pdf"]])          # B citing A's document
        raise AssertionError("B was allowed to cite A's document")
    except AccessDenied:
        pass


def test_failures_are_clear_and_logged():
    conn = connect(":memory:")
    tmp = Path(tempfile.mkdtemp())
    try:
        bad = tmp / "broken.pdf"; bad.write_bytes(b"this is not a pdf")
        r = register_pdf(conn, bad, scope="shared", doc_type="statute")
        assert r.status == "failed" and r.message.startswith("open_pdf")
        r2 = register_pdf(conn, tmp / "missing.pdf", scope="shared", doc_type="statute")
        assert r2.status == "failed" and r2.message.startswith("hash")
        r3 = register_pdf(conn, ROOT / "data/matters/matter-a/petition.pdf", scope="client_A",
                          doc_type="petition", pages=(99,))
        assert r3.status == "failed" and "pages" in r3.message
        assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0   # nothing half-saved
        steps = {r["step"] for r in conn.execute("SELECT step FROM ingest_log WHERE level='error'")}
        assert {"open_pdf", "hash", "pages"} <= steps, steps
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_bad_supersede_is_rejected():
    """Both attempts must be refused, so nothing is written to the shared test database."""
    conn, _ = loaded()
    ids = _ids(conn)
    before = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    # (1) v1 is already superseded by v2: it cannot be superseded a second time
    r = register_pdf(conn, ROOT / "data/matters/matter-b/response.pdf", scope="client_A",
                     doc_type="reply", pages=(1,), supersedes=ids["response_v1.pdf"])
    assert r.status == "failed" and "already superseded" in r.message, r
    # (2) a correction may not cross client scopes
    r = register_pdf(conn, ROOT / "data/matters/matter-b/response.pdf", scope="client_B",
                     doc_type="reply", pages=(1,), supersedes=ids["petition.pdf"])
    assert r.status in ("failed", "duplicate"), r
    r = register_pdf(conn, ROOT / "data/matters/matter-a/response_v2.pdf", scope="client_B",
                     doc_type="reply", pages=(1,), supersedes=ids["petition.pdf"])
    assert r.status == "failed" and "client_A" in r.message, r
    assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == before


def test_not_found_vs_denied():
    conn, _ = loaded()
    try:
        Vault(conn, "A").get_document("A-9999"); raise AssertionError("expected NotFound")
    except NotFound:
        pass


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
