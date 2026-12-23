"""build.py -- build the small knowledge graph from 11 public corpus records (src/graph/records.json).

Nodes
  case:<case_family_id>          a judgment (records of one family, e.g. two copies of Maula Bux, are ONE case)
  section:<Act> s.<n>            a section of a named Act ("Indian Contract Act, 1872 s.74")
  statute:<record_id>            a supplied statutory extract
Links (every link stores the EXACT sentence that supports it: record_id, char_start, char_end, text)
  mentions   case    -> section   the judgment cites "Section 74 of the Contract Act"
  defined_in section -> statute   the extract contains that section's heading and text
  cites      case    -> case      the judgment names the other case in full ("Fateh Chand v. Balkishan Das")
A "cites"/"mentions" link only shows that a source is MENTIONED.  It does not show the court agreed with it,
or that the law is unchanged (the extracts are snapshots whose current status is not verified).

Names are never merged by similarity.  A case is linked only by its full two-party name; a bare "Saw Pipes"
(could be ONGC v Saw Pipes or State of Gujarat v Saw Pipes) is recorded as AMBIGUOUS and not linked.  A section number
with no Act next to it is linked only if the SAME document names the Act for the SAME number elsewhere
(confidence 'inferred_same_doc'); otherwise it is recorded as ambiguous and not linked.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import networkx as nx

from ..corpus.chunker import sentence_units

ROOT = Path(__file__).resolve().parents[2]
RECORDS = Path(__file__).with_name("records.json")

KNOWN_ACTS = [
    ("Indian Contract Act, 1872", re.compile(r"^(?:Indian\s+)?Contract\s+Act", re.I)),
    ("Arbitration and Conciliation Act, 1996", re.compile(r"^Arbitration\s+(?:and\s+Conciliation\s+)?Act", re.I)),
    ("Limitation Act, 1963", re.compile(r"^Limitation\s+Act", re.I)),
]
STATUTE_ACT = {"statute-contract-extract": "Indian Contract Act, 1872",
               "statute-arbitration-extract": "Arbitration and Conciliation Act, 1996",
               "statute-limitation-extract": "Limitation Act, 1963"}

# Full two-party names only.  (regex written per case; generic short names are deliberately NOT here.)
V = r"\s+v(?:s|ersus)?\.?\s+"
CASE_NAMES = {
    "sc-796c056cd27c4167": re.compile(r"Fateh\s+Chand" + V + r"Balkishan", re.I),
    "sc-7e4e483983b04ca5": re.compile(r"Maula\s+Bux" + V + r"Union", re.I),
    "sc-26aa2adfaf277f30": re.compile(r"Maula\s+Bux" + V + r"Union", re.I),
    "sc-2438a5933b0f5db1": re.compile(r"(?:Oil\s*(?:and|&)\s*Natural\s+Gas\s+Corp\w*(?:\s+Ltd\.?)?|ONGC)" + V + r"Saw\s+Pipes", re.I),
    "sc-a2ed0c333c005b26": re.compile(r"Kailash\s+Nath\s+Associates" + V + r"Delhi\s+Development", re.I),
    "sc-74f1b1c23655d62b": re.compile(r"State\s+of\s+Gujarat(?:\s+(?:and|&)\s+Anr\.?)?" + V + r"(?:M/s\.?\s+)?Saw\s+Pipes", re.I),
    "sc-8fcec41b4f558d04": re.compile(r"Satyabrata\s+Ghose" + V + r"Mugneeram", re.I),
    "sc-da665960dda3434a": re.compile(r"Sahakari\s+Khand\s+Udyog" + V, re.I),
}
SHORT_NAMES = {   # bare short names -> which cases they could mean (all are ambiguous unless a full name matched)
    "Fateh Chand": ["sc-796c056cd27c4167"], "Maula Bux": ["sc-7e4e483983b04ca5", "sc-26aa2adfaf277f30"],
    "Saw Pipes": ["sc-2438a5933b0f5db1", "sc-74f1b1c23655d62b"], "Kailash Nath": ["sc-a2ed0c333c005b26"],
    "Satyabrata": ["sc-8fcec41b4f558d04"],
}

SEC = re.compile(r"\b[Ss]ections?\s+(\d{1,3}[A-Z]?(?:\s*\(\w{1,3}\))*(?:\s*(?:,|and|&|or)\s*\d{1,3}[A-Z]?(?:\s*\(\w{1,3}\))*)*)")
ACT_AFTER = re.compile(r"^[^.;]{0,60}?\b(?:of|under|in)\s+(?:the\s+)?([A-Z][A-Za-z&]*\s+(?:(?:[A-Z][A-Za-z&]*|of|and|for)\s+){0,6}?(?:Act|Code)\b(?:,?\s*\d{4})?)")


def norm_act(raw: str) -> str:
    raw = re.sub(r"\s+", " ", raw).strip(" ,.")
    for name, rx in KNOWN_ACTS:
        if rx.match(raw):
            return name
    return re.sub(r",?\s*\d{4}$", "", raw)


def case_key(rec: dict) -> str:
    return f"case:{rec['case_family_id']}"


def sentence_span(text: str, units: list, pos: int) -> tuple[int, int]:
    for s, e, _ in units:
        if s <= pos < e:
            return s, e
    return pos, min(len(text), pos + 200)


def load_selection() -> list[dict]:
    return json.loads(RECORDS.read_text(encoding="utf8"))["records"]


def build(records: list[dict]) -> tuple[nx.MultiDiGraph, list[dict], dict]:
    """records: all 244 corpus records.  Returns (graph, links, report)."""
    by_id = {r["document_id"]: r for r in records}
    sel = [s["id"] for s in load_selection()]
    G, links = nx.MultiDiGraph(), []
    report = {"ambiguous_sections": [], "ambiguous_case_mentions": [], "unlinked_sections": [], "records": sel}

    def add_link(kind, src, dst, rec_id, s, e, conf, **extra):
        text = by_id[rec_id]["text"][s:e]
        link = {"link_id": f"L{len(links) + 1:03d}", "type": kind, "src": src, "dst": dst, "record_id": rec_id,
                "char_start": s, "char_end": e, "text": text, "confidence": conf, **extra}
        assert by_id[rec_id]["text"][s:e] == text
        links.append(link)
        G.add_edge(src, dst, key=link["link_id"], **{k: v for k, v in link.items() if k not in ("src", "dst")})

    for rid in sel:
        r = by_id[rid]
        if r["document_type"] == "statutory_extract":
            G.add_node(f"statute:{rid}", kind="statute", record_id=rid, label=r["title"])
        else:
            G.add_node(case_key(r), kind="case", label=r["title"], records=[], family=r["case_family_id"])
    for rid in sel:
        r = by_id[rid]
        if r["document_type"] != "statutory_extract":
            G.nodes[case_key(r)]["records"].append(rid)

    # 1) statute sections: heading -> defined_in
    head = re.compile(r"(?:^|\n)[ \t]*(\d{1,3}[A-Z]?)\.\s*([A-Z][^—]{3,200}?)\.\s*—")
    for rid, act in STATUTE_ACT.items():
        if rid not in sel:
            continue
        t, units = by_id[rid]["text"], sentence_units(by_id[rid]["text"])
        for m in head.finditer(t):
            s = m.start(1)
            e = sentence_span(t, units, min(len(t) - 1, s + 250))[1]
            node = f"section:{act} s.{m.group(1)}"
            G.add_node(node, kind="section", act=act, number=m.group(1),
                       title=re.sub(r"\s+", " ", m.group(2)).strip())
            add_link("defined_in", node, f"statute:{rid}", rid, s, e, "explicit")

    # 2) judgments: section mentions and case citations
    for rid in sel:
        r = by_id[rid]
        if r["document_type"] == "statutory_extract":
            continue
        t, units, me = r["text"], sentence_units(r["text"]), case_key(r)
        mentions = []                                      # (number, act or None, start, end)
        for m in SEC.finditer(t):
            nums = re.findall(r"\d{1,3}[A-Z]?", re.sub(r"\(\w{1,3}\)", "", m.group(1)))
            a = ACT_AFTER.match(t[m.end(): m.end() + 140])
            act = norm_act(a.group(1)) if a else None
            if act in (None, "Act", "Code"):                  # "the Act" alone says nothing about WHICH Act
                act = None
            s, e = sentence_span(t, units, m.start())
            for n in nums:
                mentions.append((n, act, s, e))
        explicit = {(n, a) for n, a, _, _ in mentions if a}
        doc_act = {n: a for n, a in explicit}
        seen = set()
        for n, act, s, e in mentions:
            conf = "explicit"
            if act is None:
                act, conf = doc_act.get(n), "inferred_same_doc"
            if act is None:
                report["ambiguous_sections"].append({"record_id": rid, "section": n, "char_start": s, "char_end": e})
                continue
            if (n, act, s) in seen:
                continue
            seen.add((n, act, s))
            node = f"section:{act} s.{n}"
            if node not in G:
                G.add_node(node, kind="section", act=act, number=n, title=None)
            add_link("mentions", me, node, rid, s, e, conf)

        for other in sel:
            o = by_id[other]
            if other not in CASE_NAMES or o["case_family_id"] == r["case_family_id"] or other not in sel:
                continue
            if o["document_type"] == "statutory_extract":
                continue
            for m in CASE_NAMES[other].finditer(t):
                s, e = sentence_span(t, units, m.start())
                add_link("cites", me, case_key(o), rid, s, e, "name_match", cited_name=m.group(0))
        covered = [(m.start(), m.end()) for k, rx in CASE_NAMES.items() if k in sel for m in rx.finditer(t)]
        for short, cands in SHORT_NAMES.items():
            for m in re.finditer(re.escape(short), t):
                if any(a - 40 <= m.start() <= b for a, b in covered):
                    continue                               # part of a full-name citation already linked
                if any(by_id[c]["case_family_id"] == r["case_family_id"] for c in cands) and len(cands) == 1:
                    continue                               # the case talking about itself
                report["ambiguous_case_mentions"].append(
                    {"record_id": rid, "short_name": short, "could_be": cands, "char_start": m.start()})

    # sections that are mentioned but the supplied extracts do not contain them
    for n, d in G.nodes(data=True):
        if d.get("kind") == "section" and not any(l["type"] == "defined_in" and l["src"] == n for l in links):
            report["unlinked_sections"].append(n)
    report["unlinked_sections"].sort()
    return G, links, report


def summarize(G, links, report) -> dict:
    kinds = {}
    for l in links:
        kinds[l["type"]] = kinds.get(l["type"], 0) + 1
    return {"nodes": G.number_of_nodes(), "links": len(links), "links_by_type": kinds,
            "ambiguous_sections": len(report["ambiguous_sections"]),
            "ambiguous_case_mentions": len(report["ambiguous_case_mentions"]),
            "sections_without_statute_text": report["unlinked_sections"]}
