"""minutes.py -- turn (span, predicted role) rows into structured minutes WITHOUT adding information.

Rules (all visible in the output):
  * every item quotes its span verbatim and carries speaker, turn, span id and character offsets into the transcript;
    `verify()` re-checks each quote against the transcript text.
  * action owner = stated only: first-person commitment by the speaker ("I will ..."), or a named person addressed /
    assigned ("Arjun, please ...", "Meera will ...").  Otherwise `not stated` -- the chair is never assumed.
  * action deadline = a date inside the action span, or the DEADLINE span of the same turn that follows (or, failing
    that, precedes) it; each DEADLINE binds once.  Otherwise `not stated`.
  * a RECOMMENDATION stays a proposal.  A later DECISION that rejects/defers it (overlapping words) marks it `not adopted`;
    a later DECISION/ACTION that accepts it marks it `adopted`.  It never becomes an action by itself.
  * a later cancellation/withdrawal that overlaps an earlier action marks that action `cancelled`; a later DEADLINE that
    says moved/revised/extended for an earlier action updates its date and keeps the old one in `history`.
  * a short acknowledgement ("I accept that action") is attached to the action it answers, not listed as a new task.
"""
from __future__ import annotations

import re

from ..review.textutil import dates

_STOP = set("the a an of to in on for and or that this is was were be been by it its as at with from has have had we i you "
            "our your will would should can could please also any not no do does did so if then than which who".split())
_FIRST = re.compile(r"\bI(?:'ll|’ll)\b|\bI\s+(?:will|shall|accept|agree|commit|undertake|am going to)\b")
_REJECT = re.compile(r"\b(not agreed|have not agreed|not agree|no one is authori[sz]ed|rejected?|declined?|deferred?|hold off|"
                     r"will not|won't|do not send|not to send|shelved?|not proceed)\b", re.I)
_ACCEPT = re.compile(r"\b(agreed|approved?|accepted|let's|go ahead|we will|will proceed|decided to)\b", re.I)
_CANCEL = re.compile(r"\b(cancel\w*|withdraw\w*|drop(?:ped)?|no longer|scrap\w*|call(?:ed)? off|abandon\w*|not (?:going to )?proceed)\b", re.I)
_REVISE = re.compile(r"\b(moved|pushed|revised?|extended?|now|instead|brought forward|postponed|rescheduled|change|make it|updated?)\b", re.I)
_SYN = {"dispatch": "send", "forward": "send", "email": "send", "mail": "send", "external": "client"}
_ACK = re.compile(r"^\s*(?:i|we)\s+(?:accept|agree|confirm|acknowledge)\b[^.]{0,40}\b(action|task|that)\b|^\s*agreed\b|^\s*noted\b", re.I)
_DOCW = re.compile(r"\b(copy|copies|certificate|bank statement|payment advice|deed|receipts?|documents?|register|extract|affidavit|"
                   r"agreement|contract|letter|bank records?|entries)\b", re.I)
_GET = re.compile(r"\b(collect|obtain|request|ask for|send|provide|produce|retrieve|supply|procure|bring|share|get|arrange)\b", re.I)
_ABSENT = re.compile(r"\b(missing|not (?:yet )?(?:seen|checked|received|available|supplied|provided|located)|no .{0,30}(?:copy|record|entry)|"
                     r"without|lost|incomplete|unsigned|illegible|not (?:been )?(?:produced|attached))\b", re.I)


def words(s: str) -> set[str]:
    return {_SYN.get(w, w)[:5] for w in re.findall(r"[a-z]{3,}", s.lower()) if w not in _STOP}


def _overlap(a: str, b: str) -> int:
    return len(words(a) & words(b))


def speakers_of(text: str, spans: list[dict]) -> list[str]:
    names = {s["speaker"] for s in spans}
    m = re.search(r"Speakers?:\s*([^\n]+)", text)
    if m:
        names |= {n.strip() for n in re.findall(r"([A-Z][a-z]+)\s*\(", m.group(1))}
    return sorted(names)


def owner_of(span: dict, names: list[str]) -> dict:
    t = span["text"]
    if _FIRST.search(t):
        neg = bool(re.search(r"\bI\s+(?:will|shall)\s+not\b|\bI(?:'ll|’ll)\s+not\b", t))
        return {"value": span["speaker"], "basis": "first-person commitment by the speaker",
                **({"kind": "undertaking not to"} if neg else {})}
    alt = "|".join(re.escape(n) for n in names)
    if alt:
        m = re.match(rf"^\s*({alt})\b[,:]?\s+(?:please|will|to|shall|can you|could you|should)\b", t) \
            or re.search(rf"\b({alt})\s+(?:will|to|shall)\b", t)
        if m:
            return {"value": m.group(1), "basis": "person named in the span"}
    return {"value": "not stated", "basis": "no responsible person is named in the span"}


def _date(text: str) -> dict:
    d = dates(text)
    return {"raw": text.strip(), "iso": d[0] if d else None}


def item(s: dict, role: str, conf=None) -> dict:
    d = {"span_id": s["span_id"], "turn_id": s["turn_id"], "speaker": s["speaker"], "role": role, "quote": s["text"],
         "start": s["offset_start"], "end": s["offset_end"]}
    if conf is not None:
        d["confidence"] = round(float(conf), 3); d["needs_check"] = conf < 0.6
    return d


def build(transcript: str, spans: list[dict], roles: list[str], confidences: list[float] | None = None, meeting_id: str = "") -> dict:
    """spans: supplied spans in order; roles: predicted (or gold) role per span."""
    conf = confidences or [None] * len(spans)
    names = speakers_of(transcript, spans)
    S = [dict(s, role=r, conf=c, idx=i) for i, (s, r, c) in enumerate(zip(spans, roles, conf))]
    out = {"meeting_id": meeting_id, "participants": names, "facts": [], "document_status": [], "legal": [], "decisions": [],
           "actions": [], "proposals": [], "open_questions": [], "risks": [], "events": [], "deadlines_unattached": [],
           "required_documents": []}
    by_role = lambda r: [s for s in S if s["role"] == r]

    # ---- actions -------------------------------------------------------------------------------------------
    actions = []
    for s in by_role("ACTION_ITEM"):
        if _ACK.match(s["text"]) and actions:
            actions[-1].setdefault("accepted_by", []).append(item(s, "ACTION_ITEM", s["conf"])); continue
        a = item(s, "ACTION_ITEM", s["conf"])
        a.update(owner=owner_of(s, names), deadline={"value": "not stated"}, status="active", history=[], _idx=s["idx"])
        if dates(s["text"]):
            a["deadline"] = {"value": _date(s["text"])["iso"], "raw": s["text"], "basis": "date inside the action span"}
        actions.append(a)
    used = set()
    for d in by_role("DEADLINE"):
        tgt = None
        if _REVISE.search(d["text"]):          # a revised date for an EARLIER action that already has one
            old_dates = set(dates(d["text"])[1:])
            cand = [a for a in actions if a["_idx"] < d["idx"] and a["deadline"]["value"] != "not stated"
                    and (_overlap(a["quote"], d["text"]) >= 1 or a["deadline"]["value"] in old_dates)]
            tgt = cand[-1] if cand else None
        if tgt is None:
            same = [a for a in actions if a["turn_id"] == d["turn_id"] and a["deadline"]["value"] == "not stated"]
            prior = [a for a in same if a["_idx"] < d["idx"]]
            after = [a for a in same if a["_idx"] > d["idx"]]
            tgt = (prior[-1:] or after[:1] or [None])[0]
        if tgt is None:
            out["deadlines_unattached"].append(dict(item(d, "DEADLINE", d["conf"]), date=_date(d["text"])["iso"])); continue
        ds = dates(d["text"])
        new = {"value": ds[0] if ds else "stated without a calendar date", "raw": d["text"], "basis": f"DEADLINE span {d['span_id']}"}
        if tgt["deadline"]["value"] != "not stated":
            tgt["history"].append({"superseded_deadline": tgt["deadline"], "by": d["span_id"]})
        tgt["deadline"] = new; tgt["deadline_source"] = item(d, "DEADLINE", d["conf"])

    # ---- decisions, cancellations, proposals ---------------------------------------------------------------
    for s in by_role("DECISION"):
        dec = item(s, "DECISION", s["conf"])
        dec["text"] = re.sub(r"^\s*decision:\s*", "", s["text"], flags=re.I)
        dec["effect"] = "rejects or defers" if _REJECT.search(s["text"]) else "cancels earlier work" if _CANCEL.search(s["text"]) else "records a choice"
        out["decisions"].append(dec)
        if _CANCEL.search(s["text"]):
            cand = [(a, _overlap(a["quote"], s["text"])) for a in actions if a["_idx"] < s["idx"] and a["status"] == "active"]
            top = max((n for _, n in cand), default=0)
            for a, n in cand:                      # only the best-matching earlier action(s), never every loose overlap
                if n >= 2 and n == top:
                    a["status"] = f"cancelled by {s['span_id']}"
    for s in by_role("RECOMMENDATION"):
        p = item(s, "RECOMMENDATION", s["conf"]); p["status"] = "proposed - no commitment recorded"
        for d in by_role("DECISION") + by_role("ACTION_ITEM"):
            if d["idx"] > s["idx"] and _overlap(s["text"], d["text"]) >= 2:
                if _REJECT.search(d["text"]):
                    p["status"] = f"not adopted (see {d['span_id']})"; break
                if d["role"] == "DECISION" and _ACCEPT.search(d["text"]):
                    p["status"] = f"adopted (see {d['span_id']})"; break
        out["proposals"].append(p)
    for a in actions:
        a.pop("_idx")
    out["actions"] = actions

    # ---- the other sections: verbatim, attributed -----------------------------------------------------------
    for role, key in (("FACT", "facts"), ("DOCUMENT_STATUS", "document_status"), ("OPEN_QUESTION", "open_questions"),
                      ("RISK", "risks"), ("LEGAL_REFERENCE", "legal"), ("LEGAL_INTERPRETATION", "legal")):
        out[key] += [item(s, role, s["conf"]) for s in by_role(role)]
    for s in by_role("SCHEDULED_EVENT"):
        out["events"].append(dict(item(s, "SCHEDULED_EVENT", s["conf"]), date=_date(s["text"])["iso"]))
    for s in by_role("DEADLINE"):
        if not any(a.get("deadline_source", {}).get("span_id") == s["span_id"] for a in actions) \
                and not any(x["span_id"] == s["span_id"] for x in out["deadlines_unattached"]):
            out["deadlines_unattached"].append(dict(item(s, "DEADLINE", s["conf"]), date=_date(s["text"])["iso"]))
    out["required_documents"] = (
        [dict(a, why="action to obtain / send a document") for a in actions if _DOCW.search(a["quote"]) and _GET.search(a["quote"])
         and a["owner"].get("kind") != "undertaking not to"] +
        [dict(x, why="document reported missing / unverified") for x in out["document_status"] if _ABSENT.search(x["quote"])])
    return out


def verify(minutes: dict, transcript: str) -> list[str]:
    """Return a list of problems (empty = every quote is exactly the transcript text at its offsets, every stated owner
    is the speaker or appears in the span)."""
    bad = []

    def walk(o):
        if isinstance(o, dict):
            if "quote" in o and "start" in o:
                if transcript[o["start"]:o["end"]] != o["quote"]:
                    bad.append(f"{o['span_id']}: quote does not match the transcript at its offsets")
            if "owner" in o and o["owner"]["value"] != "not stated":
                if o["owner"]["value"] != o["speaker"] and o["owner"]["value"] not in o["quote"]:
                    bad.append(f"{o['span_id']}: owner {o['owner']['value']} is neither the speaker nor named in the span")
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(minutes)
    return bad


def to_markdown(m: dict) -> str:
    L = [f"# Minutes: {m['meeting_id']}", f"Participants: {', '.join(m['participants'])}", ""]

    def q(x):
        flag = " (low confidence - check)" if x.get("needs_check") else ""
        return f"“{x['quote']}” — {x['speaker']}, {x['turn_id']}/{x['span_id']}{flag}"
    L.append("## Decisions")
    L += [f"- {q(d)} [{d['effect']}]" for d in m["decisions"]] or ["- none recorded"]
    L.append("\n## Actions (only what was assigned or committed)")
    for a in m["actions"]:
        dl = a["deadline"]["value"] + (f" ({a['deadline']['raw']})" if a["deadline"].get("raw") else "")
        L.append(f"- {q(a)}\n  - owner: {a['owner']['value']}; deadline: {dl}; status: {a['status']}")
    if not m["actions"]:
        L.append("- none recorded")
    L.append("\n## Proposals (not commitments)")
    L += [f"- {q(p)} — {p['status']}" for p in m["proposals"]] or ["- none"]
    for title, key in (("Required / missing documents", "required_documents"), ("Open questions", "open_questions"), ("Risks", "risks"),
                       ("Scheduled events", "events"), ("Deadlines not tied to an action", "deadlines_unattached"),
                       ("Legal references and interpretations", "legal"), ("Document status", "document_status"),
                       ("Facts as stated in the meeting (assertions, not verified)", "facts")):
        L.append(f"\n## {title}")
        L += [f"- {q(x)}" + (f" — {x['why']}" if x.get("why") else "") for x in m[key]] or ["- none"]
    return "\n".join(L) + "\n"
