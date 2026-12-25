"""Task 4 part 1: payment extraction, side-by-side comparison, claim checks, client scoping."""
from pathlib import Path

import pytest

from src.common.access import AccessDenied, Vault
from src.common.db import connect
from src.ingest.register import load_required
from src.review import claims as CL
from src.review.payments import extract_payment
from src.review.textutil import norm
from src.review.workspace import compare_documents, open_evidence

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "data/matters/matter-a/petition.pdf").exists(), reason="data not present")
_c = {}


def db():
    if "c" not in _c:
        _c["c"] = connect(":memory:"); load_required(_c["c"], ROOT)
    return _c["c"]


def ids(client):
    v = Vault(db(), client)
    return v, {d["filename"]: d["doc_id"] for d in v.list_documents(include_superseded=True)}


def test_extracted_values_match_the_reference_but_are_not_read_from_it():
    import json
    ref = json.load(open(ROOT / "data/references/review_example.json"))
    v, f = ids("A")
    pet = extract_payment(v.get_document(f["petition.pdf"]), v.get_page(f["petition.pdf"], 1))["fields"]
    rep = extract_payment(v.get_document(f["response_v1.pdf"]), v.get_page(f["response_v1.pdf"], 1))["fields"]
    for fld in ref["fields"]:
        for side, got in (("petition", pet), ("response_v1", rep)):
            want = fld[side]; g = got[fld["field"]]
            assert g["value"] == want["value"], (fld["field"], side)
            assert norm(g["evidence"]["text"]) == norm(want["evidence"]["exact_text"])
    assert pet["payment_date"]["value"] is None and pet["payment_date"]["status"] == "missing"


def test_corrected_reply_changes_only_the_date_and_old_citation_flags_newer_copy():
    v, f = ids("A")
    old = compare_documents(v, f["petition.pdf"], f["response_v1.pdf"], use_cache=False)
    new = compare_documents(v, f["petition.pdf"], f["response_v2.pdf"], use_cache=False)
    date = lambda r: next(x for x in r["rows"] if x["field"] == "payment_date")
    assert date(old)["right"]["value"] == "2026-03-28" and date(new)["right"]["value"] == "2026-03-30"
    assert date(new)["left"]["value"] is None                      # the petition's date stays missing
    assert old["reply_is_current"] is False and "newer copy" in old["notice"] and new["reply_is_current"] is True
    ev = open_evidence(v, date(old)["right"]["evidence"])
    assert "28 March 2026" in ev["sentence"] and "newer copy" in ev["notice"]


def test_cache_is_keyed_by_document_copy():
    v, f = ids("A")
    a = compare_documents(v, f["petition.pdf"], f["response_v1.pdf"])
    b = compare_documents(v, f["petition.pdf"], f["response_v2.pdf"])
    a2 = compare_documents(v, f["petition.pdf"], f["response_v1.pdf"])
    assert a2["from_cache"] and a2["rows"][2]["right"]["value"] == "2026-03-28" and b["rows"][2]["right"]["value"] == "2026-03-30"


def test_all_nine_supplied_claims_and_no_private_leak():
    cl = CL.load_claims(ROOT / "data/references/claim_checks.jsonl")
    res = CL.run_all(db(), cl); sc = CL.score(res, cl)
    assert sc["accuracy"] == 1.0 and sc["false_acceptance_rate"] == 0.0 and sc["supported_accepted"] == 3
    c07 = next(r for r in res if r["claim_id"] == "C07")
    assert c07["evidence"] is None and "B-LOTUS" not in c07["reason"] and "Malabar" not in c07["reason"] and "7 April" not in c07["reason"]


def test_counterfactual_changes_only_the_cited_evidence():
    cl = {c["claim_id"]: c for c in CL.load_claims(ROOT / "data/references/claim_checks.jsonl")}
    v = Vault(db(), "A")
    assert cl["C03"]["claim"] == cl["C04"]["claim"]
    assert CL.check_claim(cl["C03"], v)["decision"] == "supported" and CL.check_claim(cl["C04"], v)["decision"] == "unsupported"


def test_client_b_never_sees_a():
    v = Vault(db(), "B")
    assert "A-CEDAR-741" not in v.visible_text()
    a_id = ids("A")[1]["petition.pdf"]
    with pytest.raises(AccessDenied):
        v.get_document(a_id)


# --- claims I wrote myself AFTER tuning on C01-C09 (a sanity check on generalisation, not a benchmark) ---------
OWN = [
    ("The respondent states that payment was completed in full.", "response_v1.pdf", "The respondent says payment was completed in full.", "supported"),
    ("The respondent proved that payment was completed in full.", "response_v1.pdf", "The respondent says payment was completed in full.", "unsupported"),
    ("The petitioner says it received INR 400,000.", "petition.pdf", "The petitioner says it has received only INR 80,000.", "unsupported"),
    ("The petition says INR 80,000 was received on 15 March 2026.", "petition.pdf", "The\npetition does not state the date of the INR 80,000 receipt.", "unsupported"),
    ("The petitioner says the invoice is for INR 480,000.", "petition.pdf", "Invoice INV-2026-017 is for INR 480,000.", "supported"),
    ("The reply says INR 80,000 was received.", "petition.pdf", "The petitioner says it has received only INR 80,000.", "unsupported"),
]


@pytest.mark.parametrize("claim,file,quote,expected", OWN)
def test_own_claims(claim, file, quote, expected):
    v, f = ids("A")
    doc = v.get_document(f[file])
    c = {"claim_id": "X", "claim": claim, "cited_evidence": {"source_file": doc["rel_path"], "version_id": f"v{doc['version']}",
         "page": 1, "exact_text": quote}}
    assert CL.check_claim(c, v)["decision"] == expected
