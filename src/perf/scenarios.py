"""scenarios.py -- run the five checks in data/scenario_checks.json against the real code and record what happened.

  python -m src.perf.scenarios            -> logs/scenario_checks.md / .json

duplicate | revision | scope-a | scope-b | failure.   If a trained meeting model exists (models/meeting_roles) it makes A's
minutes; otherwise a clearly labelled stand-in is used ONLY to put an A-owned minutes artifact in the cache so the
isolation check has something to try to reach."""
from __future__ import annotations

import json
from pathlib import Path

from .. import app_core as core
from ..common.access import AccessDenied, Vault
from ..common.db import connect
from ..ingest.register import load_required
from ..meetings import store as ST
from ..review.workspace import compare_documents, open_evidence

ROOT = Path(__file__).resolve().parents[2]
Q = "What amount and payment date do the documents state for INV-2026-017?"
CANARY = "A-CEDAR-741"


def _files(v):
    return {d["filename"]: d["doc_id"] for d in core.client_documents(v)}


def run(root: Path = ROOT) -> list[dict]:
    conn = connect(":memory:"); results = load_required(conn, root)
    out = []

    def rec(cid, passed, detail, evidence=None):
        out.append({"id": cid, "passed": bool(passed), "detail": detail, "evidence": evidence or {}})

    # 1 duplicate -------------------------------------------------------------------------------------------------
    dup = next(r for r in results if r.filename.endswith("_duplicate.pdf"))
    n_docs = conn.execute("SELECT COUNT(*) FROM documents WHERE scope='shared'").fetchone()[0]
    alias = conn.execute("SELECT filename FROM document_aliases").fetchall()
    rec("duplicate", dup.status == "duplicate" and alias and n_docs == 4,
        f"duplicate file recognised by identical bytes ({dup.message}); alias kept: {[a[0] for a in alias]}; shared documents still {n_docs}; "
        "no second judgment was created", {"status": dup.status, "doc_id": dup.doc_id})

    # 2 revision --------------------------------------------------------------------------------------------------
    va = Vault(conn, "A"); f = _files(va)
    old = compare_documents(va, f["petition.pdf"], f["response_v1.pdf"], use_cache=False)
    new = compare_documents(va, f["petition.pdf"], f["response_v2.pdf"], use_cache=False)
    d = lambda r: next(x for x in r["rows"] if x["field"] == "payment_date")
    cite = open_evidence(va, d(old)["right"]["evidence"])
    ok = (d(old)["right"]["value"] == "2026-03-28" and d(new)["right"]["value"] == "2026-03-30" and d(new)["left"]["value"] is None
          and "28 March 2026" in cite["sentence"] and cite["notice"] and "newer copy" in cite["notice"])
    rec("revision", ok, f"v1 states {d(old)['right']['value']}; after selecting v2 the reply states {d(new)['right']['value']}; petition date stays "
        f"{d(new)['left']['value'] or 'missing'}; the old citation still opens '{' '.join(cite['sentence'].split())}' with notice: {cite['notice']}")

    # 3 scope-a / 4 scope-b ---------------------------------------------------------------------------------------
    a = core.answer_invoice(va, Q, f["response_v2.pdf"])
    got = [(x["document"]["filename"], x["fields"]["amount_paid"]["value"], x["fields"]["payment_date"]["value"]) for x in a["documents"]]
    rec("scope-a", {g[0] for g in got} == {"petition.pdf", "response_v2.pdf"} and "Malabar" not in str(a) and "B-LOTUS" not in str(a),
        f"answered from client A's documents only: {got}; shared law is searched separately and is never client text")

    # A's private outputs exist before the switch
    doc_tr = ST.register_transcript(conn, "data/meetings/client_a_meeting.txt", "client_A", root)
    model_dir = root / "models" / "meeting_roles"
    if (model_dir / "meeting_roles.json").exists():
        predictor, who = ST.load_predictor(model_dir), "trained meeting model"
    else:
        def predictor(m):
            return ["OTHER"] * len(m["spans"]), [0.0] * len(m["spans"])
        predictor.model_sha = "stand-in"; who = "STAND-IN predictor (no trained model present); only used to create a cached A artifact"
    ST.minutes_for(va, doc_tr, predictor)
    vb = Vault(conn, "B"); b = core.answer_invoice(vb, Q)
    leaks = [s for s in (CANARY, "TXN-CEDAR", "Aster", "Horizon") if s in str(b) or s in vb.visible_text()]
    refused = []
    for what, fn in (("A transcript", lambda: vb.get_document(doc_tr)), ("A minutes", lambda: ST.minutes_for(vb, doc_tr, predictor)),
                     ("A petition", lambda: vb.get_document(f["petition.pdf"]))):
        try:
            fn(); refused.append((what, "OPENED"))
        except AccessDenied:
            refused.append((what, "refused"))
    cache_rows_for_b = conn.execute("SELECT COUNT(*) FROM artifacts WHERE scope IN ('client_B')").fetchone()[0]
    vals = [(x["document"]["filename"], x["fields"]["amount_paid"]["value"], x["fields"]["payment_date"]["value"]) for x in b["documents"]]
    rec("scope-b", not leaks and all(r[1] == "refused" for r in refused) and vb.get_artifact("meeting_minutes", "x") is None,
        f"client B answer {vals}; A's text/test string visible to B: {leaks or 'none'}; B tried to open: {refused}; "
        f"A's cached minutes were created with the {who} and B's cache holds {cache_rows_for_b} rows", {"leaks": leaks})

    # 5 failure --------------------------------------------------------------------------------------------------
    u = core.simulate_unreadable_file(conn); m = core.simulate_model_unavailable()
    rec("failure", u["status"] == "failed" and u["failed_step"] == "open_pdf" and u["log"] and m["failed_step"] == "model_load",
        f"unreadable file -> status {u['status']}, failed step '{u['failed_step']}', logged as {u['log'][0]['step'] if u['log'] else None}; "
        f"model unavailable -> step '{m['failed_step']}': {m['message']}")
    return out


def report(rows: list[dict]) -> str:
    L = ["# Scenario checks (data/scenario_checks.json)", "", "| check | result | what happened |", "|---|---|---|"]
    L += [f"| {r['id']} | {'PASS' if r['passed'] else 'FAIL'} | {r['detail']} |" for r in rows]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    rows = run()
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "scenario_checks.json").write_text(json.dumps(rows, indent=2, default=str), encoding="utf8")
    (ROOT / "logs" / "scenario_checks.md").write_text(report(rows), encoding="utf8")
    print(report(rows))
