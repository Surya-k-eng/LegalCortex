"""workspace.py -- what the UI calls for the client-evidence review.  Everything goes through a Vault, so the
selected client can only ever see its own files plus shared law."""
from __future__ import annotations

import hashlib

from ..common.access import Vault
from .payments import compare, extract_payment


def current_reply(vault: Vault, family_id: str) -> dict:
    """The reply the lawyer chose to use now (the latest version unless `select` was used)."""
    return vault.current_version(_first_doc(vault, family_id))


def _first_doc(vault: Vault, family_id: str) -> str:
    rows = vault.conn.execute("SELECT doc_id FROM documents WHERE family_id=? AND scope IN (%s) ORDER BY version LIMIT 1"
                              % ",".join("?" * len(vault.allowed_scopes)), (family_id, *vault.allowed_scopes)).fetchone()
    if rows is None:
        raise LookupError(f"no document family {family_id} for client {vault.client}")
    return rows[0]


def compare_documents(vault: Vault, petition_id: str, reply_id: str, *, use_cache: bool = True) -> dict:
    """Side-by-side payment table for the two chosen documents.  The cache key contains both file hashes, so a
    different copy (v1 vs v2) can never be answered from the other copy's cached result."""
    pdoc, rdoc = vault.get_document(petition_id), vault.get_document(reply_id)
    key = hashlib.sha256(f"{pdoc['sha256']}|{rdoc['sha256']}|payments-v1".encode()).hexdigest()[:24]
    if use_cache and (hit := vault.get_artifact("payment_comparison", key)):
        return dict(hit, from_cache=True)
    left = extract_payment(pdoc, vault.get_page(petition_id, 1))
    right = extract_payment(rdoc, vault.get_page(reply_id, 1))
    newer = vault.resolve_citation(reply_id, 1)
    out = {"left": left, "right": right, "rows": compare(left, right), "reply_is_current": newer["is_current"],
           "notice": newer["notice"], "from_cache": False}
    vault.save_artifact("payment_comparison", key, out, source_doc_ids=[petition_id, reply_id])
    return out


def open_evidence(vault: Vault, evidence: dict) -> dict:
    """Open a cell's evidence: the original cited copy, the sentence, and a notice if a newer copy exists."""
    c = vault.resolve_citation(evidence["doc_id"], evidence["page"])
    return {"filename": c["document"]["filename"], "version": c["document"]["version"], "page": evidence["page"],
            "sentence": evidence["text"], "start": evidence["start"], "end": evidence["end"],
            "page_text": c["page"]["text"], "notice": c["notice"], "is_current": c["is_current"]}
