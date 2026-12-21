"""register.py -- the loader: PDF file -> IDs, scope, version -> database.

ingest.py only turns a page into text.  THIS file decides what the document IS
(which client owns it, which doc it replaces, whether we already have it) and
stores it.  Reading text stays separate from storing it.

    python -m src.ingest.register            # load the 9 required pages into storage/legalcortex.db
    python -m src.ingest.register --reset    # delete the database first
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from ..common.db import (DEFAULT_DB, SCOPES, connect, dumps, log_event, next_doc_id,
                         now_iso)
from .ingest import ingest_page, sha256_file
from .native_reader import page_count as pdf_page_count


@dataclass
class RegisterResult:
    status: str                  # 'registered' | 'duplicate' | 'failed'
    doc_id: str | None
    scope: str
    version: int | None = None
    pages_stored: int = 0
    message: str = ""
    filename: str = ""


def register_pdf(conn: sqlite3.Connection, path: str | Path, *, scope: str, doc_type: str,
                 pages: tuple[int, ...] | list[int] = (1,), language: str = "auto",
                 family_id: str | None = None, supersedes: str | None = None,
                 root: str | Path | None = None) -> RegisterResult:
    """Register one PDF (and extract only the listed pages). Never raises on bad files:
    failures come back as status='failed' and are written to ingest_log."""
    path = Path(path)
    rel = str(path.relative_to(root)) if root and path.is_absolute() and Path(root) in path.parents else str(path)
    fail = lambda step, msg: (log_event(conn, "error", step, msg, path=rel),
                              RegisterResult("failed", None, scope, message=f"{step}: {msg}",
                                             filename=path.name))[1]

    if scope not in SCOPES:
        return fail("register", f"unknown scope {scope!r}")

    # --- 1. identity: hash the bytes ----------------------------------------
    try:
        sha = sha256_file(str(path))
    except Exception as e:
        return fail("hash", f"cannot read {path.name}: {e}")

    # --- 2. duplicate in the SAME scope? -> alias, no re-extraction ----------
    dup = conn.execute("SELECT doc_id, version FROM documents WHERE sha256=? AND scope=?",
                       (sha, scope)).fetchone()
    if dup:
        conn.execute("INSERT OR IGNORE INTO document_aliases (doc_id, filename, rel_path, seen_at) "
                     "VALUES (?,?,?,?)", (dup["doc_id"], path.name, rel, now_iso()))
        conn.commit()
        log_event(conn, "info", "duplicate", f"{path.name} has identical bytes to {dup['doc_id']}; "
                  f"recorded as alias, not stored again", doc_id=dup["doc_id"], path=rel)
        return RegisterResult("duplicate", dup["doc_id"], scope, dup["version"], 0,
                              f"identical bytes to {dup['doc_id']}", path.name)
    other = conn.execute("SELECT doc_id, scope FROM documents WHERE sha256=? AND scope<>?",
                         (sha, scope)).fetchone()
    if other:   # same bytes in another scope are kept SEPARATE on purpose
        log_event(conn, "warning", "duplicate",
                  f"{path.name} has the same bytes as {other['doc_id']} ({other['scope']}); "
                  f"keeping a separate copy in {scope}", path=rel)

    # --- 3. is it a readable PDF, and are the pages real? --------------------
    try:
        n_pages = pdf_page_count(str(path))
    except Exception as e:
        return fail("open_pdf", f"{path.name} is not a readable PDF: {e}")
    bad = [p for p in pages if not 1 <= p <= n_pages]
    if bad:
        return fail("pages", f"{path.name} has {n_pages} pages; requested {bad}")

    # --- 4. version link ------------------------------------------------------
    version = 1
    if supersedes:
        old = conn.execute("SELECT * FROM documents WHERE doc_id=?", (supersedes,)).fetchone()
        if old is None:
            return fail("version", f"cannot supersede unknown document {supersedes}")
        if old["scope"] != scope:
            return fail("version", f"{supersedes} is in {old['scope']}; a correction must stay in {scope}")
        if old["superseded_by"]:
            return fail("version", f"{supersedes} is already superseded by {old['superseded_by']}")
        version = old["version"] + 1
        family_id = old["family_id"]

    # --- 5. extract (slow: OCR) BEFORE the transaction -----------------------
    records = [ingest_page(str(path), p, language) for p in pages]
    doc_lang = next((r["language"] for r in records if r["text"]), None)
    if doc_lang is None and language != "auto":
        doc_lang = language

    # --- 6. one atomic write ---------------------------------------------------
    with conn:
        doc_id = next_doc_id(conn, scope)
        conn.execute(
            "INSERT INTO documents (doc_id, scope, sha256, filename, rel_path, source_format, doc_type,"
            " language, page_count, family_id, version, supersedes, registered_at)"
            " VALUES (?,?,?,?,?,'pdf',?,?,?,?,?,?,?)",
            (doc_id, scope, sha, path.name, rel, doc_type, doc_lang, n_pages,
             family_id or doc_id, version, supersedes, now_iso()))
        if supersedes:
            conn.execute("UPDATE documents SET superseded_by=? WHERE doc_id=?", (doc_id, supersedes))
        for r in records:
            conn.execute(
                "INSERT INTO pages (doc_id, page_no, category, language, method, text, trusted,"
                " quality_json, ocr_json, checks_json, warnings_json, error_json, extracted_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (doc_id, r["page_no"], r["category"], r["language"], r["method"], r["text"],
                 int(r["trusted"]), dumps(r["quality"]), dumps(r["ocr"]), dumps(r["checks"]),
                 dumps(r["warnings"]), dumps(r["error"]), now_iso()))
    for r in records:
        if r["error"]:
            log_event(conn, "error", r["error"]["step"],
                      f"{path.name} p{r['page_no']}: {r['error']['message']}", doc_id=doc_id, path=rel)
        elif not r["trusted"]:
            log_event(conn, "warning", "ocr", f"{path.name} p{r['page_no']}: text not trusted "
                      f"({'; '.join(r['warnings'])})", doc_id=doc_id, path=rel)
    return RegisterResult("registered", doc_id, scope, version, len(records), "", path.name)


# ----------------------------------------------------------------------------
# Loader for the assignment's required files
# ----------------------------------------------------------------------------
def _client_doc_type(stem: str) -> str:
    if stem.startswith("petition"):
        return "petition"
    if stem.startswith("response"):
        return "reply"
    return "private_note" if "note" in stem else "client_document"


def load_required(conn: sqlite3.Connection, root: str | Path = ".",
                  required_json: str = "data/required_inputs.json") -> list[RegisterResult]:
    """Register exactly the files/pages named in data/required_inputs.json.
    Convention used ONLY by this loader: files named *_v<N>.pdf in one client folder are
    successive versions of one document (vN+1 supersedes vN).  A real upload flow passes
    supersedes= explicitly."""
    root = Path(root)
    req = json.loads((root / required_json).read_text(encoding="utf8"))
    results: list[RegisterResult] = []

    for s in req["pdf_processing_samples"]:
        name = Path(s["path"]).name
        dtype = "ocr_exercise" if name.startswith("controlled_ocr") else "statute"
        results.append(register_pdf(conn, root / s["path"], scope="shared", doc_type=dtype,
                                    pages=s["pages"], language=s.get("language", "auto"), root=root))

    d = req["duplicate_check"]       # same bytes as the original -> alias, nothing re-extracted
    results.append(register_pdf(conn, root / d["alias"], scope="shared", doc_type="statute",
                                pages=(), language="hi", root=root))

    for key, scope, prefix in (("client_a", "client_A", "A"), ("client_b", "client_B", "B")):
        last_in_family: dict[str, str] = {}
        for p in req["client_files"][key]:
            stem = Path(p).stem
            m = re.match(r"(.+?)_v(\d+)$", stem)
            base = m.group(1) if m else stem
            family = f"{prefix}-{base}"
            res = register_pdf(conn, root / p, scope=scope, doc_type=_client_doc_type(stem),
                               pages=(1,), language="en", family_id=family,
                               supersedes=last_in_family.get(family), root=root)
            if res.status == "registered":
                last_in_family[family] = res.doc_id
            results.append(res)
    return results


def print_summary(conn: sqlite3.Connection, results: list[RegisterResult]) -> None:
    print(f"{'status':11} {'doc_id':7} {'scope':9} v  file")
    for r in results:
        print(f"{r.status:11} {str(r.doc_id):7} {r.scope:9} {r.version or '-'}  {r.filename}"
              + (f"   <- {r.message}" if r.message else ""))
    docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    pgs = conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
    al = conn.execute("SELECT COUNT(*) FROM document_aliases").fetchone()[0]
    db_file = conn.execute("PRAGMA database_list").fetchone()["file"] or ":memory:"
    print(f"\n{docs} documents, {pgs} pages, {al} alias(es) in {db_file}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Load the required PDFs into the database.")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--reset", action="store_true", help="delete the database file first")
    a = ap.parse_args()
    if a.reset and Path(a.db).exists():
        Path(a.db).unlink()
    conn = connect(a.db)
    print_summary(conn, load_required(conn, "."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
