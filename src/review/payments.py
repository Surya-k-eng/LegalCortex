"""payments.py -- read the payment status, amount paid and payment date out of ONE document's page text.

Everything is found by rules over the sentences of the selected document; no supplied value is hard-coded and
no reference file is read.  Each filled field carries the exact sentence, its page and its [start, end) offsets
in the stored page text, plus WHO made the statement (a party's assertion, never a court finding).

A field that the document does not state is reported as `missing` -- with the sentence that says so when there is
one -- and is never filled from an invoice date, a due date or another document.
"""
from __future__ import annotations

import re

from .textutil import Sentence, amounts, dates, norm, sentences

PARTY = {"petition": "petitioner", "reply": "respondent", "response": "respondent"}
_PAY_VERB = re.compile(r"\b(received|paid|remitted|credited|payment (?:was|were) made)\b")
_NOT_PAID_AMOUNT = re.compile(r"\b(unpaid|outstanding|remains?|remaining|balance|due on|issued|ceiling|negotiat)")
_FULL = re.compile(r"\b(payment (?:was )?(?:completed )?in full|paid in full|fully paid|payment was completed in full)\b")
_PARTIAL = re.compile(r"\b(received only|only .{0,40}(?:received|paid)|partial(?:ly)? (?:paid|payment)|part payment|"
                      r"[\d,]+ remains? unpaid|remains? unpaid)\b")
_CLAUSE = re.compile(r"\band\b|;|,\s+but\b|\bwhile\b")
_NEGATED = re.compile(r"\b(denies|denied|disputes|disputed|not|never|no)\b")
_DATE_MISSING = re.compile(r"\b(does not state the date|date .{0,40}(?:not stated|not given|is missing|omitted)|"
                           r"no date (?:is )?(?:stated|given))")


def _author(text: str) -> str:
    """'MALABAR TRADING - PRIVATE MATTER NOTE' -> 'Malabar Trading' (the heading names the author)."""
    first = text.strip().split("\n")[0]
    return first.split(" - ")[0].title() if " - " in first else "author of the document"


def _ev(doc: dict, page_no: int, s: Sentence) -> dict:
    return {"doc_id": doc["doc_id"], "filename": doc["filename"], "version": doc["version"], "page": page_no,
            "start": s.start, "end": s.end, "text": s.text}


def extract_payment(doc: dict, page: dict) -> dict:
    """doc: Vault.get_document(); page: Vault.get_page().  Returns {party, fields:{status,amount_paid,payment_date}}."""
    text, page_no = page["text"], page["page_no"]
    sents = sentences(text)
    party = PARTY.get(doc["doc_type"]) or _author(text)
    who = f"{party.capitalize()}'s assertion ({doc['filename']}, p.{page_no}); not a court finding"
    base = {"made_by": party, "label": who}

    def paid_clause(s):                       # the clause that reports an amount paid/received (not 'remains unpaid')
        for c in _CLAUSE.split(s.text):
            n = norm(c)
            if amounts(c) and _PAY_VERB.search(n) and not _NOT_PAID_AMOUNT.search(n):
                return c
        return None
    amount_s, amount_c = None, None
    for s in sents:
        if (c := paid_clause(s)) is not None:
            amount_s, amount_c = s, c; break
    status_s, status = None, None
    for s in sents:
        n = norm(s.text)
        if _PARTIAL.search(n):
            status_s, status = s, "partial_payment_asserted"; break
        if _FULL.search(n) and not re.search(r"\b(denies|denied|disputes|not)\b[^.]{0,60}\b(in full|fully paid)", n):
            status_s, status = s, "full_payment_asserted"; break

    fields = {
        "payment_status": {**base, "value": status, "evidence": _ev(doc, page_no, status_s) if status_s else None},
        "amount_paid": {**base, "value": amounts(amount_c)[0] if amount_s else None, "currency": "INR",
                        "evidence": _ev(doc, page_no, amount_s) if amount_s else None},
    }
    d_in_sentence = dates(amount_c) if amount_s else []
    if d_in_sentence:
        fields["payment_date"] = {**base, "value": d_in_sentence[0], "evidence": _ev(doc, page_no, amount_s)}
    else:
        miss = next((s for s in sents if _DATE_MISSING.search(norm(s.text))), None)
        fields["payment_date"] = {**base, "value": None, "status": "missing",
                                  "evidence": _ev(doc, page_no, miss) if miss else None}
    for f in ("payment_status", "amount_paid"):
        if fields[f]["value"] is None:
            fields[f]["status"] = "missing"
    return {"document": {k: doc[k] for k in ("doc_id", "filename", "version", "doc_type", "scope")},
            "party": party, "fields": fields}


def compare(left: dict, right: dict) -> list[dict]:
    """Side-by-side rows for the three fields.  Statements are assertions, so a difference is a conflict between
    accounts and not a finding about what really happened."""
    rows = []
    for f in ("payment_status", "amount_paid", "payment_date"):
        a, b = left["fields"][f], right["fields"][f]
        if a["value"] is None and b["value"] is None:
            verdict = "both_missing"
        elif a["value"] is None or b["value"] is None:
            verdict = "one_missing_one_asserted"
        elif a["value"] == b["value"]:
            verdict = "assertions_agree"
        else:
            verdict = "conflicting_assertions_no_court_finding"
        rows.append({"field": f, "left": a, "right": b, "comparison": verdict})
    return rows
