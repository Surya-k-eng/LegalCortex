"""chunker.py -- split the 244 public records into passages and load them into `passages`.

Rules (all enforced by tests/test_chunker.py):
  * The record text is NEVER changed.  Every passage satisfies
        record_text[char_start:char_end] == passage.text
    with zero-based, end-exclusive Unicode code-point offsets (the same convention
    as the evaluation reference passages), so citations can point at exact text.
  * Chunks break on sentence boundaries (paragraph boundaries preferred), target
    ~1200 characters, never exceed MAX_CHARS, and carry a small sentence-aligned
    overlap so an answer that straddles a boundary is still whole in one chunk.
  * Statutory extracts are chunked page by page using their page_map, so every
    statute passage sits on exactly one physical PDF page (passages.pdf_page) and
    links to the registered PDF (passages.pdf_doc_id) when it has been registered.
  * passage_id = '<record_id>:<start>-<end>'.

    python -m src.corpus.chunker                  # load into storage/legalcortex.db
    python -m src.corpus.chunker --stats          # print statistics, write nothing
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from ..common.db import DEFAULT_DB, connect, log_event

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = ROOT / "data" / "clean_corpus" / "documents.jsonl"

TARGET_CHARS = 1200      # aim for chunks about this long
MIN_CHARS = 400          # avoid tiny chunks unless the record itself is tiny
MAX_CHARS = 1600         # hard ceiling
OVERLAP_CHARS = 250      # sentence-aligned overlap between neighbouring chunks

SOURCE_TYPE = {"judgment": "judgment", "statutory_extract": "statute"}


@dataclass(frozen=True)
class Passage:
    passage_id: str
    record_id: str
    char_start: int
    char_end: int
    text: str
    source_type: str
    pdf_page: int | None = None


# ---------------------------------------------------------------------------
# 1. Sentence units (offsets into the original text)
# ---------------------------------------------------------------------------
_ABBREV = {
    "mr", "mrs", "ms", "dr", "st", "no", "nos", "v", "vs", "rs", "re", "ors", "anr",
    "sec", "secs", "art", "arts", "cl", "ltd", "co", "corp", "pvt", "inc", "vol", "p", "pp",
    "para", "paras", "ch", "cf", "viz", "ie", "eg", "etc", "hon", "ble", "shri", "smt",
    "m/s", "dt", "ed", "eds", "ibid", "supra", "j", "jj", "c", "cj", "sd", "s", "r", "o",
    "addl", "dy", "govt", "dept", "mfg", "regd", "assn", "est", "approx", "sr", "jr", "prof",
}
_CAND = re.compile(r"[.?!][\"'\u201d\u2019)\]]*(\s+)")
_STARTER = re.compile(r"[A-Z0-9(\"'\u201c\u2018\[]")
_INITIALS = re.compile(r"^(?:[A-Za-z]\.)+[A-Za-z]?$")
_MARKER = re.compile(r"^\(?\d+[.)]?$")


def _is_boundary(text: str, m: re.Match) -> bool:
    """Is the '.', '?' or '!' ending at m a real sentence end (not an abbreviation / list number)?"""
    nxt = m.end()
    if nxt >= len(text) or not _STARTER.match(text[nxt]):
        return False
    punct = text[m.start()]
    if punct != ".":
        return True
    ws = m.start()
    while ws > 0 and not text[ws - 1].isspace():
        ws -= 1
    token = text[ws:m.start() + 1]                       # e.g. 'Ors.', '1-5-1947.', '2.'
    if _MARKER.match(token) and ws > 0 and text[ws - 1] == "\n":
        return False                                     # paragraph number such as '2.'
    if _MARKER.match(token) and (ws == 0 or text[:ws].strip() == ""):
        return False
    bare = token.rstrip(".").lower()
    if bare in _ABBREV or _INITIALS.match(token):
        return False
    if len(bare) == 1 and bare.isalpha():
        return False
    return True


def _split_long(text: str, start: int, end: int, limit: int) -> list[tuple[int, int]]:
    """Cut an over-long span at whitespace so no piece exceeds `limit` (last resort)."""
    out, s = [], start
    while end - s > limit:
        cut = s + limit
        w = max(text.rfind(" ", s + limit // 2, cut), text.rfind("\n", s + limit // 2, cut))
        cut = w + 1 if w > s else cut                    # no whitespace at all: hard cut
        piece_end = cut
        while piece_end > s and text[piece_end - 1].isspace():
            piece_end -= 1                               # pieces never end in whitespace
        if piece_end > s:
            out.append((s, piece_end))
        s = cut
        while s < end and text[s].isspace():
            s += 1                                       # ...or start with it
    if end > s:
        out.append((s, end))
    return out


def sentence_units(text: str, lo: int = 0, hi: int | None = None) -> list[tuple[int, int, bool]]:
    """(start, end, starts_paragraph) for each sentence in text[lo:hi]; spans are trimmed of
    surrounding whitespace and none is longer than TARGET_CHARS."""
    hi = len(text) if hi is None else hi
    units: list[tuple[int, int, bool]] = []
    for pm in re.finditer(r"[^\n]*?(?:\S[\s\S]*?)(?=\n[ \t]*\n|\Z)", text[lo:hi]):
        ps, pe = lo + pm.start(), lo + pm.end()
        while ps < pe and text[ps].isspace():
            ps += 1
        while pe > ps and text[pe - 1].isspace():
            pe -= 1
        if pe <= ps:
            continue
        cuts, s = [], ps
        for m in _CAND.finditer(text, ps, pe):
            if m.end() < pe and _is_boundary(text, m):
                cuts.append((s, m.start(1)))
                s = m.end()
        cuts.append((s, pe))
        first = True
        for a, b in cuts:
            for x, y in _split_long(text, a, b, TARGET_CHARS):
                if y > x:
                    units.append((x, y, first))
                    first = False
    return units


# ---------------------------------------------------------------------------
# 2. Packing sentences into chunks
# ---------------------------------------------------------------------------
def pack(units: list[tuple[int, int, bool]], *, target: int = TARGET_CHARS, min_chars: int = MIN_CHARS,
         max_chars: int = MAX_CHARS, overlap: int = OVERLAP_CHARS) -> list[tuple[int, int]]:
    """Greedy packing -> list of (char_start, char_end).  Neighbouring chunks overlap by whole sentences."""
    n = len(units)
    span = lambda i, j: units[j - 1][1] - units[i][0]
    chunks: list[tuple[int, int]] = []
    i, prev_j = 0, 0
    while i < n:
        j = i + 1
        while j < n and span(i, j + 1) <= target:
            j += 1
        j = max(j, prev_j + 1) if i > 0 else j           # always add new text beyond the previous chunk
        if j < n and span(i, j) < min_chars and span(i, j + 1) <= max_chars:
            j += 1                                       # too small to stand alone: take one more
        if j < n and not units[j][2]:                    # would cut mid-paragraph: prefer a paragraph edge
            p = max((k for k in range(i + 1, j) if units[k][2] and span(i, k) >= target // 2), default=None)
            if p is not None:
                j = p
        if j < n and span(j, n) < min_chars // 2 and span(i, n) <= max_chars:
            j = n                                        # don't leave a sliver for a last chunk
        chunks.append((units[i][0], units[j - 1][1]))
        if j >= n:
            break
        k = next((k for k in range(i + 1, j) if span(k, j) <= overlap), j)
        if k == j and j - 1 > i and units[j - 1][1] - units[j - 1][0] <= 2 * overlap:
            k = j - 1                                    # last sentence is a bit long: still repeat it whole
        if k < j and span(k, j + 1) > max_chars:
            k = j                                        # no room for overlap AND new text: start fresh
        prev_j = j
        i = k if k > i else j
    return chunks


# ---------------------------------------------------------------------------
# 3. Records -> passages
# ---------------------------------------------------------------------------
def _segments(rec: dict) -> list[tuple[int, int, int | None]]:
    """(start, end, pdf_page) regions that are chunked independently."""
    text = rec["text"]
    pm = rec.get("page_map") or []
    if rec["document_type"] == "statutory_extract" and pm:
        segs = [(p["offset_start"], p["offset_end"], p["page"]) for p in sorted(pm, key=lambda p: p["offset_start"])]
        covered = sum(e - s for s, e, _ in segs)
        if segs[0][0] < 0 or segs[-1][1] > len(text) or covered > len(text):
            raise ValueError(f"{rec['document_id']}: page_map does not fit the text")
        return segs
    return [(0, len(text), None)]


def chunk_record(rec: dict) -> list[Passage]:
    text, rid = rec["text"], rec["document_id"]
    stype = SOURCE_TYPE.get(rec["document_type"], rec["document_type"])
    out: list[Passage] = []
    for lo, hi, page in _segments(rec):
        units = sentence_units(text, lo, hi)
        for s, e in pack(units):
            out.append(Passage(f"{rid}:{s}-{e}", rid, s, e, text[s:e], stype, page))
    return out


def read_corpus(path: str | Path = DEFAULT_CORPUS) -> list[dict]:
    recs = []
    with open(path, encoding="utf8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if hashlib.sha256(rec["text"].encode("utf8")).hexdigest() != rec["text_sha256"]:
                    raise ValueError(f"{rec['document_id']}: text does not match its text_sha256")
                recs.append(rec)
    return recs


def _pdf_doc_ids(conn: sqlite3.Connection, recs: list[dict]) -> dict[str, str | None]:
    """record_id -> doc_id of its registered PDF (matched on file name; shared scope, current copy)."""
    out: dict[str, str | None] = {}
    for r in recs:
        pdf = r.get("original_pdf")
        if not pdf:
            continue
        name = re.split(r"[\\/]", pdf)[-1]
        row = conn.execute("SELECT doc_id FROM documents WHERE scope='shared' AND filename=? "
                           "AND superseded_by IS NULL ORDER BY doc_id LIMIT 1", (name,)).fetchone()
        out[r["document_id"]] = row["doc_id"] if row else None
    return out


def load_passages(conn: sqlite3.Connection, corpus_path: str | Path = DEFAULT_CORPUS) -> dict:
    """(Re)build the passages table from the corpus in one transaction.  Safe to re-run."""
    recs = read_corpus(corpus_path)
    pdf_ids = _pdf_doc_ids(conn, recs)
    rows, by_id = [], {r["document_id"]: r for r in recs}
    for rec in recs:
        for p in chunk_record(rec):
            assert by_id[p.record_id]["text"][p.char_start:p.char_end] == p.text
            rows.append((p.passage_id, p.record_id, p.char_start, p.char_end, p.text, p.source_type,
                         pdf_ids.get(p.record_id) if p.pdf_page is not None else None, p.pdf_page))
    with conn:
        conn.execute("DELETE FROM passages")
        conn.executemany("INSERT INTO passages (passage_id, record_id, char_start, char_end, text, "
                         "source_type, pdf_doc_id, pdf_page) VALUES (?,?,?,?,?,?,?,?)", rows)
    unlinked = [k for k, v in pdf_ids.items() if v is None]
    if unlinked:
        log_event(conn, "warning", "chunk", f"statute PDFs not registered yet, pdf_doc_id left empty for: "
                  f"{', '.join(unlinked)} (re-run after register)")
    log_event(conn, "info", "chunk", f"{len(rows)} passages from {len(recs)} records")
    return {"records": len(recs), "passages": len(rows), "unlinked_statutes": unlinked}


def describe(recs: list[dict]) -> str:
    import statistics as st
    lens = [len(p.text) for r in recs for p in chunk_record(r)]
    return (f"{len(lens)} passages from {len(recs)} records; chars min {min(lens)}, "
            f"median {int(st.median(lens))}, mean {int(st.mean(lens))}, max {max(lens)}; "
            f"<{MIN_CHARS}: {sum(x < MIN_CHARS for x in lens)}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Chunk the public corpus into the passages table.")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    ap.add_argument("--stats", action="store_true", help="print statistics only, write nothing")
    a = ap.parse_args()
    if a.stats:
        print(describe(read_corpus(a.corpus)))
        return 0
    conn = connect(a.db)
    res = load_passages(conn, a.corpus)
    print(f"{res['passages']} passages from {res['records']} records -> {a.db}")
    if res["unlinked_statutes"]:
        print("note: statute PDFs not registered yet; run  python -m src.ingest.register  then this again "
              "to fill pdf_doc_id")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
