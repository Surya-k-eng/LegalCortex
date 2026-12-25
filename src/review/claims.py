"""claims.py -- does the CITED passage back the claim?

Method (rules, no model; every step is reported in the result so a lawyer can see why):
  0. permission  the cited document must be visible to the selected client (Vault).  Another client's file is
                 refused and its text is never returned.  Shared public law is allowed.
  1. locate      read the cited text from the document itself (the stored page / the corpus record), not from the
                 claim file.  If the quoted passage is not in the cited document, the decision is `needs_review`.
  2. attribution what kind of statement does the CLAIM make (court finding / 'establishes' / parties agree / a
                 party says / plain fact) and what kind does the PASSAGE record (a party's assertion, a dispute,
                 a stated absence)?  Turning an assertion into a finding, or a dispute into agreement, is rejected.
  3. values      every amount and date in the claim must appear in the passage; a different date is a contradiction;
                 a date the passage says is not stated is missing information.
  4. source      'the reply says ...' cannot be backed by a sentence from the petition (and vice versa).
  5. wording     share of the claim's content words found in the passage.  Only used when steps 2-4 raise no
                 objection: high -> supported, middling -> needs_review, low -> unsupported.
`supported` means "the passage says this" (e.g. as a party's assertion).  It never means the payment happened.

The checker's inputs are the claim text, the cited evidence and the selected client.  The expected decision in
claim_checks.jsonl is read only by `score()`.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..common.access import AccessDenied, NotFound, Vault
from .textutil import amounts, dates, norm

SUPPORTED, UNSUPPORTED, REVIEW = "supported", "unsupported", "needs_review"
_FINDING_CLAIM = re.compile(r"\b(court|tribunal|judge)\s+(found|held|ruled|decided|determined)\b|"
                            r"\b(establish(?:es|ed)?|prove[sd]?|proof|confirm(?:s|ed)?|conclusively|adjudicat\w+)\b")
_AGREE_CLAIM = re.compile(r"\b(parties|both|all)\b.{0,30}\bagree\w*\b|\b(admit|admitted|undisputed|uncontested)\b")
_ASSERT_CLAIM = re.compile(r"\b(says?|said|states?|stated|asserts?|asserted|alleges?|alleged|claims?|claimed|contends?)\b")
_FINDING_EV = re.compile(r"\b(court|tribunal|judge)\b.{0,30}\b(found|held|ruled|decided|determined)\b|\bit is held\b|\bwe hold\b")
_DISPUTE_EV = re.compile(r"\b(disputes?|disputed|denies|denied|contests?|contested)\b")
_ABSENT_EV = re.compile(r"\b(does not state|not stated|no .{0,30}(?:recorded|stated)|is missing|omitted)\b")
_NEG = re.compile(r"\b(not|no|never|none|neither|nor|without)\b")
_SOURCE = (("petition", re.compile(r"\b(petition|petitioner)\b")), ("reply", re.compile(r"\b(reply|response|respondent)\b")))
_STOP = set("the a an of to in on for and or that this is was were be been by it its as at with from has have had "
            "says say said states state stated asserts asserted claims claimed which who whom than then also".split())
_DOC_KIND = {"petition": "petition", "reply": "reply", "response": "reply"}


def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", norm(s)) if w not in _STOP and len(w) > 1}


def _result(claim, decision, reason, ev=None, checks=None) -> dict:
    return {"claim_id": claim.get("claim_id"), "claim": claim["claim"], "decision": decision, "reason": reason,
            "evidence": ev, "checks": checks or {}}


class _Evidence(Exception):
    def __init__(self, decision, reason):
        self.decision, self.reason = decision, reason


def locate_private(vault: Vault, cited: dict) -> tuple[str, dict]:
    """Find the cited document by file, check the client may read it, and return (passage text, evidence info)."""
    rel = cited["source_file"].replace("\\", "/")
    row = vault.conn.execute("SELECT doc_id FROM documents WHERE REPLACE(rel_path,'\\','/') LIKE ? ORDER BY version DESC",
                             ("%" + rel,)).fetchall()
    if not row:
        raise _Evidence(REVIEW, f"cited file {rel} is not registered in the app")
    version_wanted = str(cited.get("version_id", "")).lstrip("v")
    docs = [d[0] for d in row]
    try:
        doc = vault.get_document(docs[0])
    except AccessDenied as e:
        raise _Evidence(UNSUPPORTED, f"blocked: the cited evidence belongs to another client ({e}); its text is not shown")
    if version_wanted and str(doc["version"]) != version_wanted:
        raise _Evidence(REVIEW, f"cited version v{version_wanted} does not match registered version {doc['version']}")
    page = vault.get_page(doc["doc_id"], int(cited.get("page", 1)))
    text = page["text"]
    quote = norm(cited["exact_text"])
    flat = norm(text)
    if quote not in flat:
        raise _Evidence(REVIEW, "the quoted passage was not found in the cited page (wrong page, version or text)")
    # map the quote back to offsets in the stored page text (whitespace-insensitive search)
    pat = r"\s+".join(re.escape(w) for w in re.sub(r"\s+", " ", cited["exact_text"]).strip().split(" "))
    m = re.search(pat, text) or re.search(pat, text.replace("ﬁ", "fi"))
    info = {"doc_id": doc["doc_id"], "filename": doc["filename"], "version": doc["version"], "page": page["page_no"],
            "start": m.start() if m else None, "end": m.end() if m else None,
            "text": text[m.start():m.end()] if m else cited["exact_text"], "doc_type": doc["doc_type"]}
    return info["text"], info


def locate_public(cited: dict, corpus_text) -> tuple[str, dict]:
    full = corpus_text(cited["document_id"])
    if full is None:
        raise _Evidence(REVIEW, f"public document {cited['document_id']} is not in the shared library")
    a, b = cited["offset_start"], cited["offset_end"]
    if norm(full[a:b]) != norm(cited["exact_text"]):
        raise _Evidence(REVIEW, "the cited offsets do not contain the quoted text in the shared library")
    return full[a:b], {"doc_id": cited["document_id"], "filename": "public law library", "version": None, "page": None,
                       "start": a, "end": b, "text": full[a:b], "doc_type": "public_authority"}


def check_claim(claim: dict, vault: Vault, corpus_text=None) -> dict:
    """claim: {'claim_id','claim','cited_evidence': {...}} -> decision record.  Never reads reference_status."""
    cited = claim["cited_evidence"]
    try:
        passage, ev = (locate_public(cited, corpus_text) if "text_sha256" in cited and "source_file" not in cited
                       else locate_private(vault, cited))
    except _Evidence as e:
        return _result(claim, e.decision, e.reason)
    c, p = norm(claim["claim"]), norm(passage)
    chk = {}

    # 2. attribution
    kind = ("finding" if _FINDING_CLAIM.search(c) else "agreement" if _AGREE_CLAIM.search(c)
            else "assertion" if _ASSERT_CLAIM.search(c) else "plain")
    ev_kind = ("finding" if _FINDING_EV.search(p) else "dispute" if _DISPUTE_EV.search(p)
               else "absent" if _ABSENT_EV.search(p) else "assertion" if _ASSERT_CLAIM.search(p) else "plain")
    chk["claim_kind"], chk["passage_kind"] = kind, ev_kind
    if kind == "finding" and ev_kind != "finding":
        why = "does not state it" if ev_kind == "absent" else "only records a party's assertion" if ev_kind == "assertion" else "does not record a court finding"
        return _result(claim, UNSUPPORTED, f"The claim says a court found/established this, but the cited passage {why}.", ev, chk)
    if kind == "agreement" and ev_kind == "dispute":
        return _result(claim, UNSUPPORTED, "The claim says the parties agree, but the cited passage records a dispute/denial.", ev, chk)

    # 3. values
    ca, pa = set(amounts(claim["claim"])), set(amounts(passage))
    cd, pd = set(dates(claim["claim"])), set(dates(passage))
    chk.update(claim_amounts=sorted(ca), passage_amounts=sorted(pa), claim_dates=sorted(cd), passage_dates=sorted(pd))
    if cd and not cd <= pd:
        if pd:
            return _result(claim, UNSUPPORTED, f"The claim gives {', '.join(sorted(cd))} but the cited passage states {', '.join(sorted(pd))}.", ev, chk)
        if ev_kind == "absent":
            return _result(claim, UNSUPPORTED, "The cited passage says the date is not stated, so it cannot support the claimed date.", ev, chk)
        return _result(claim, UNSUPPORTED, f"The date {', '.join(sorted(cd))} does not appear in the cited passage.", ev, chk)
    if ca and not ca <= pa:
        return _result(claim, UNSUPPORTED, f"The amount INR {', '.join(f'{a:,}' for a in sorted(ca - pa))} does not appear in the cited passage.", ev, chk)

    # 4. source (whose statement)
    kind_doc = _DOC_KIND.get(ev["doc_type"])
    named = next((k for k, rx in _SOURCE if rx.search(c)), None)
    chk["source_named"], chk["source_doc"] = named, kind_doc
    if kind != "plain" and named and kind_doc and named != kind_doc:
        return _result(claim, UNSUPPORTED, f"The claim is about the {named}, but the cited passage comes from the {kind_doc}.", ev, chk)

    # 5. wording
    cw, pw = _words(claim["claim"]), _words(passage)
    cov = len(cw & pw) / len(cw) if cw else 0.0
    chk["word_coverage"] = round(cov, 2)
    neg_c, neg_p = bool(_NEG.search(c)), bool(_NEG.search(p))
    if neg_c != neg_p and not (ev_kind == "absent"):
        return _result(claim, REVIEW, "The claim and the passage differ in negation; a person should read both.", ev, chk)
    if not (ca or cd) and kind == "plain" and cov < 0.5:
        return _result(claim, UNSUPPORTED, f"Only {cov:.0%} of the claim's content words appear in the cited passage, and it names no amount or date to anchor it.", ev, chk)
    if cov >= 0.6:
        base = "the cited passage says this" + (" as a party's assertion" if ev_kind == "assertion" else "")
        return _result(claim, SUPPORTED, f"Amounts/dates match and {cov:.0%} of the claim's wording is in the passage: {base}. This does not show that the payment happened.", ev, chk)
    if cov >= 0.35:
        return _result(claim, REVIEW, f"Amounts/dates are consistent but only {cov:.0%} of the wording is in the passage.", ev, chk)
    return _result(claim, UNSUPPORTED, f"Only {cov:.0%} of the claim's wording is in the cited passage.", ev, chk)


# ---------------------------------------------------------------------------
# running + scoring the supplied cases
# ---------------------------------------------------------------------------
def load_claims(path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf8") if l.strip()]


def public_text_loader():
    """Lazy lookup of a public record's text by document_id (shared law library only)."""
    cache = {}

    def get(doc_id):
        if not cache:
            from ..corpus.chunker import read_corpus
            cache.update({r["document_id"]: r["text"] for r in read_corpus()})
        return cache.get(doc_id)
    return get


def vault_for(conn, matter_id: str) -> Vault:
    return Vault(conn, matter_id)                 # 'matter-a' -> client_A


def run_all(conn, claims: list[dict]) -> list[dict]:
    corpus_text = public_text_loader()
    return [check_claim(c, vault_for(conn, c["matter_id"]), corpus_text) for c in claims]


def score(results: list[dict], claims: list[dict]) -> dict:
    """Reference status is used ONLY here.  supported_as_party_assertion -> supported; every other status -> unsupported."""
    ref = {c["claim_id"]: ("supported" if c["reference_status"] == "supported_as_party_assertion" else "unsupported")
           for c in claims}
    rows, cnt = [], {SUPPORTED: 0, UNSUPPORTED: 0, REVIEW: 0}
    for r in results:
        exp = ref[r["claim_id"]]; cnt[r["decision"]] += 1
        rows.append({"claim_id": r["claim_id"], "expected": exp, "decision": r["decision"],
                     "correct": r["decision"] == exp, "reason": r["reason"]})
    n = len(rows)
    n_sup = sum(v == "supported" for v in ref.values()); n_uns = n - n_sup
    correct = sum(x["correct"] for x in rows)
    fa = sum(1 for x in rows if x["expected"] == "unsupported" and x["decision"] == SUPPORTED)
    sa = sum(1 for x in rows if x["expected"] == "supported" and x["decision"] == SUPPORTED)
    return {"rows": rows, "n": n, "decision_counts": cnt, "accuracy": correct / n,
            "false_acceptance_rate": fa / n_uns if n_uns else 0.0, "false_accepts": fa, "unsupported_total": n_uns,
            "supported_accepted": sa, "supported_total": n_sup, "needs_review": cnt[REVIEW]}


def report(sc: dict) -> str:
    L = ["# Claim checks C01-C09", "", "| claim | expected | decision | ok | reason |", "|---|---|---|---|---|"]
    for r in sc["rows"]:
        L.append(f"| {r['claim_id']} | {r['expected']} | {r['decision']} | {'yes' if r['correct'] else 'NO'} | {r['reason']} |")
    d = sc["decision_counts"]
    L += ["", f"- accuracy: {sc['accuracy']:.1%} ({round(sc['accuracy'] * sc['n'])}/{sc['n']}); needs-review answers stay in the total and are not counted correct",
          f"- false acceptance rate: {sc['false_acceptance_rate']:.1%} ({sc['false_accepts']}/{sc['unsupported_total']} unsupported claims wrongly accepted)",
          f"- supported claims accepted: {sc['supported_accepted']}/{sc['supported_total']}",
          f"- decisions: supported {d[SUPPORTED]}, unsupported {d[UNSUPPORTED]}, needs review {d[REVIEW]}"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    from pathlib import Path as _P
    from ..common.db import connect
    from ..ingest.register import load_required
    root = _P(__file__).resolve().parents[2]
    conn = connect(":memory:"); load_required(conn, root)
    cl = load_claims(root / "data/references/claim_checks.jsonl")
    res = run_all(conn, cl); sc = score(res, cl)
    (root / "logs").mkdir(exist_ok=True)
    (root / "logs" / "claim_checks.json").write_text(json.dumps({"results": res, "score": sc}, indent=2, default=str), encoding="utf8")
    (root / "logs" / "claim_checks.md").write_text(report(sc), encoding="utf8")
    print(report(sc))
