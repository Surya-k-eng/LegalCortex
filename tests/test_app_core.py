"""App-level behaviour: client-scoped invoice answers, reply selection, simulated failures."""
from pathlib import Path

import pytest

from src import app_core as core
from src.common.access import Vault
from src.common.db import connect
from src.ingest.register import load_required

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "data/matters/matter-a/petition.pdf").exists(), reason="data not present")
Q = "What amount and payment date do the documents state for INV-2026-017?"


@pytest.fixture(scope="module")
def conn():
    c = connect(":memory:"); load_required(c, ROOT); return c


def _reply(v, name):
    return next(d["doc_id"] for d in core.client_documents(v) if d["filename"] == name)


def test_scope_a_uses_selected_reply_and_only_a_documents(conn):
    v = Vault(conn, "A")
    a1 = core.answer_invoice(v, Q, _reply(v, "response_v1.pdf"))
    a2 = core.answer_invoice(v, Q, _reply(v, "response_v2.pdf"))
    dates = lambda a: [d["fields"]["payment_date"]["value"] for d in a["documents"]]
    assert dates(a1) == [None, "2026-03-28"] and dates(a2) == [None, "2026-03-30"]
    assert len(a2["documents"]) == 2                              # petition + ONE reply, never both copies
    assert "B-LOTUS" not in str(a1) and "Malabar" not in str(a1)


def test_scope_b_excludes_a_private_text(conn):
    ans = core.answer_invoice(Vault(conn, "B"), Q)
    s = str(ans)
    assert "A-CEDAR-741" not in s and "TXN-CEDAR" not in s and "Aster" not in s and "Horizon" not in s
    vals = {d["document"]["filename"]: d["fields"]["amount_paid"]["value"] for d in ans["documents"]}
    assert vals == {"private_note.pdf": 160000, "response.pdf": 160000}


def test_no_client_selected_sees_no_client_files(conn):
    assert core.client_documents(Vault(conn, None)) == []
    assert core.answer_invoice(Vault(conn, None), Q)["documents"] == []


def test_unreadable_file_failure_is_explained_and_logged(conn):
    r = core.simulate_unreadable_file(conn)
    assert r["status"] == "failed" and r["failed_step"] == "open_pdf" and r["log"] and r["log"][0]["step"] == "open_pdf"


def test_model_unavailable_gives_limited_result():
    r = core.simulate_model_unavailable()
    assert r["status"] == "failed" and r["failed_step"] == "model_load" and "limited_result" in r


def test_scenario_checks_all_pass():
    from src.perf import scenarios
    rows = scenarios.run(ROOT)
    assert [r["id"] for r in rows] == ["duplicate", "revision", "scope-a", "scope-b", "failure"]
    assert all(r["passed"] for r in rows), [r for r in rows if not r["passed"]]
