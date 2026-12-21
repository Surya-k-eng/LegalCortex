"""access.py -- the ONLY door through which the app reads documents.

A Vault is opened for one client ('A', 'B', or None = nobody selected).
Every read goes through _check(), which applies one rule:

        a row is visible  <=>  its scope is 'shared'  OR  equals the selected client's scope

So Client B can never read Client A's documents, spans, minutes or cached
outputs, and "nobody selected" sees public law only.  Because this rule lives
in one place, a new feature cannot forget it.

Old citations: every version keeps its own doc_id, so a citation to the
superseded v1 still opens v1's text -- plus a notice that a newer copy exists
(resolve_citation).
"""
from __future__ import annotations

import sqlite3

from .db import SCOPES, dumps, loads, log_event, now_iso


class AccessDenied(PermissionError):
    """The selected client may not read this item."""


class NotFound(LookupError):
    """No such document / page / artifact."""


def normalise_client(client: str | None) -> str | None:
    """'A' / 'a' / 'client_a' / 'matter-a' -> 'client_A'; None -> None (shared only)."""
    if client is None or client == "":
        return None
    c = str(client).strip().lower().replace("matter-", "").replace("client_", "").replace("client", "")
    c = c.strip("_- ")
    if c in ("a", "b"):
        return f"client_{c.upper()}"
    if client in SCOPES and client != "shared":
        return client
    raise ValueError(f"unknown client {client!r}; use 'A', 'B' or None")


class Vault:
    def __init__(self, conn: sqlite3.Connection, client: str | None = None):
        self.conn = conn
        self.client = normalise_client(client)

    # ---- the single visibility rule ---------------------------------------
    @property
    def allowed_scopes(self) -> tuple[str, ...]:
        return ("shared",) if self.client is None else ("shared", self.client)

    def _check(self, scope: str, what: str) -> None:
        if scope not in self.allowed_scopes:
            log_event(self.conn, "warning", "access", f"denied: {what} (scope {scope}) "
                      f"for client {self.client}")
            raise AccessDenied(f"{what} belongs to {scope}; selected client is "
                               f"{self.client or 'none'}")

    # ---- documents ---------------------------------------------------------
    def _doc_row(self, doc_id: str) -> sqlite3.Row:
        row = self.conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        if row is None:
            raise NotFound(f"no document {doc_id}")
        self._check(row["scope"], f"document {doc_id}")
        return row

    def get_document(self, doc_id: str) -> dict:
        return dict(self._doc_row(doc_id))

    def list_documents(self, *, include_superseded: bool = False,
                       doc_type: str | None = None) -> list[dict]:
        q = "SELECT * FROM documents WHERE scope IN (%s)" % ",".join("?" * len(self.allowed_scopes))
        args: list = list(self.allowed_scopes)
        if not include_superseded:
            q += " AND superseded_by IS NULL"
        if doc_type:
            q += " AND doc_type = ?"
            args.append(doc_type)
        q += " ORDER BY scope, doc_id"
        return [dict(r) for r in self.conn.execute(q, args)]

    def current_version(self, doc_id: str) -> dict:
        """Follow superseded_by links to the latest version of this document."""
        row = self._doc_row(doc_id)
        while row["superseded_by"]:
            row = self._doc_row(row["superseded_by"])
        return dict(row)

    # ---- pages -------------------------------------------------------------
    @staticmethod
    def _page_dict(r: sqlite3.Row) -> dict:
        return {
            "doc_id": r["doc_id"], "page_no": r["page_no"], "category": r["category"],
            "language": r["language"], "method": r["method"], "text": r["text"],
            "trusted": bool(r["trusted"]), "quality": loads(r["quality_json"]),
            "ocr": loads(r["ocr_json"]), "checks": loads(r["checks_json"]),
            "warnings": loads(r["warnings_json"]) or [], "error": loads(r["error_json"]),
        }

    def get_page(self, doc_id: str, page_no: int) -> dict:
        self._doc_row(doc_id)                      # visibility check
        r = self.conn.execute("SELECT * FROM pages WHERE doc_id=? AND page_no=?",
                              (doc_id, page_no)).fetchone()
        if r is None:
            raise NotFound(f"page {page_no} of {doc_id} was not extracted")
        return self._page_dict(r)

    def get_pages(self, doc_id: str) -> list[dict]:
        self._doc_row(doc_id)
        return [self._page_dict(r) for r in self.conn.execute(
            "SELECT * FROM pages WHERE doc_id=? ORDER BY page_no", (doc_id,))]

    def visible_text(self) -> str:
        """All page text this client may see (used by the leak test)."""
        marks = ",".join("?" * len(self.allowed_scopes))
        rows = self.conn.execute(
            f"SELECT p.text FROM pages p JOIN documents d ON d.doc_id = p.doc_id "
            f"WHERE d.scope IN ({marks})", self.allowed_scopes)
        return "\n".join(r[0] for r in rows)

    # ---- spans -------------------------------------------------------------
    def get_spans(self, doc_id: str, page_no: int | None = None,
                  label: str | None = None) -> list[dict]:
        self._doc_row(doc_id)
        q, args = "SELECT * FROM spans WHERE doc_id = ?", [doc_id]
        if page_no is not None:
            q += " AND page_no = ?"; args.append(page_no)
        if label:
            q += " AND label = ?"; args.append(label)
        out = []
        for r in self.conn.execute(q + " ORDER BY page_no, char_start", args):
            d = dict(r); d["bbox"] = loads(d.pop("bbox_json")); out.append(d)
        return out

    # ---- citations (works for superseded versions too) ---------------------
    def resolve_citation(self, doc_id: str, page_no: int) -> dict:
        """Open a citation. Always returns the ORIGINAL cited text; if a newer
        version exists the result says so (never silently swaps the text)."""
        doc = self._doc_row(doc_id)
        page = self.get_page(doc_id, page_no)
        newer = None
        if doc["superseded_by"]:
            latest = self.current_version(doc_id)
            newer = {"doc_id": latest["doc_id"], "version": latest["version"],
                     "filename": latest["filename"]}
        notice = None
        if newer:
            notice = (f"A newer copy exists: {newer['filename']} ({newer['doc_id']}, "
                      f"version {newer['version']}). This citation opens the original "
                      f"{doc['filename']} (version {doc['version']}).")
        return {"document": dict(doc), "page": page,
                "is_current": newer is None, "newer": newer, "notice": notice}

    # ---- scoped caches / generated outputs ---------------------------------
    def save_artifact(self, kind: str, cache_key: str, payload, source_doc_ids=()) -> None:
        """Store under the selected client's scope ('shared' if none selected)."""
        scope = self.client or "shared"
        for d in source_doc_ids:
            self._doc_row(d)                       # may only cite documents you can see
        self.conn.execute(
            "INSERT INTO artifacts (scope, kind, cache_key, payload_json, source_doc_ids_json, created_at) "
            "VALUES (?,?,?,?,?,?) ON CONFLICT(scope, kind, cache_key) DO UPDATE SET "
            "payload_json=excluded.payload_json, source_doc_ids_json=excluded.source_doc_ids_json, "
            "created_at=excluded.created_at",
            (scope, kind, cache_key, dumps(payload), dumps(list(source_doc_ids)), now_iso()))
        self.conn.commit()

    def get_artifact(self, kind: str, cache_key: str):
        marks = ",".join("?" * len(self.allowed_scopes))
        row = self.conn.execute(
            f"SELECT payload_json FROM artifacts WHERE kind=? AND cache_key=? AND scope IN ({marks}) "
            f"ORDER BY (scope='shared') ASC LIMIT 1",         # own scope wins over shared
            (kind, cache_key, *self.allowed_scopes)).fetchone()
        return None if row is None else loads(row[0])
