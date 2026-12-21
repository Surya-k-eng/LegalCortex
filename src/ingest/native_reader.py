"""Native (digital) PDF text reader.

Copies the selectable text layer of ONE page with PyMuPDF and judges whether
that text can be trusted.  It never OCRs; if the text layer is empty or
corrupted it just says so and ingest.py switches to OCR.

Page numbers are 1-based, as shown by a PDF viewer (NOT printed page labels).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pymupdf  # pip install pymupdf

# Latin presentation ligatures (fi, fl, ...) show up as one glyph in many PDFs
# ("ﬁled").  Expand them so search / regex see normal letters.
_LIGATURES = {
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi",
    "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st",
}

# Devanagari dependent signs: they can never start a word in correct Hindi.
_DEP = {chr(c) for c in (*range(0x0900, 0x0904), 0x093A, 0x093B,
                         *range(0x093E, 0x0950))}
_HALANT = "\u094d"


def normalise(text: str) -> str:
    """Fix ligatures and line endings only. Never touches digits, amounts or words."""
    for k, v in _LIGATURES.items():
        text = text.replace(k, v)
    return text.replace("\r\n", "\n").replace("\r", "\n")


def devanagari_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum("\u0900" <= c <= "\u097f" for c in letters) / len(letters)


def assess_quality(text: str) -> dict:
    """Return {'ok': bool, 'reasons': [...], 'metrics': {...}}.

    Catches the three real failure modes:
      * no text layer at all (scanned image),
      * broken glyph mapping ('(cid:12)', U+FFFD),
      * legacy-font Hindi, where matras start words and halants are followed
        by spaces (e.g. 'िह', 'िून् य').  Correct Hindi scores ~0 on both.
    """
    reasons: list[str] = []
    stripped = text.strip()
    words = stripped.split()

    if len(stripped) < 20:
        reasons.append("no_text_layer")
        return {"ok": False, "reasons": reasons, "metrics": {"chars": len(stripped)}}

    bad_glyphs = stripped.count("\ufffd") + len(re.findall(r"\(cid:\d+\)", stripped))
    glyph_ratio = bad_glyphs / max(1, len(stripped))
    if glyph_ratio > 0.01:
        reasons.append("broken_glyph_mapping")

    dev = devanagari_ratio(stripped)
    bad_start = sum(1 for w in words if w[0] in _DEP) / max(1, len(words))
    halant_space = len(re.findall(_HALANT + r"\s", stripped)) / max(1, len(words))
    if dev > 0.3 and (bad_start > 0.01 or halant_space > 0.01):
        reasons.append("hindi_legacy_font_corruption")

    return {
        "ok": not reasons,
        "reasons": reasons,
        "metrics": {
            "chars": len(stripped),
            "devanagari_ratio": round(dev, 3),
            "matra_word_start_ratio": round(bad_start, 3),
            "halant_space_ratio": round(halant_space, 3),
            "bad_glyph_ratio": round(glyph_ratio, 4),
        },
    }


@dataclass
class NativePage:
    path: str
    page_no: int            # 1-based
    page_count: int
    text: str               # normalised text layer ("" if none)
    has_text_layer: bool
    quality: dict = field(default_factory=dict)
    width_pt: float = 0.0
    height_pt: float = 0.0


def page_count(path: str) -> int:
    with pymupdf.open(path) as doc:
        return doc.page_count


def read_native_page(path: str, page_no: int) -> NativePage:
    """Read exactly one page (1-based). Raises ValueError for a bad page number."""
    with pymupdf.open(path) as doc:
        n = doc.page_count
        if not 1 <= page_no <= n:
            raise ValueError(f"page {page_no} out of range 1..{n} for {path}")
        page = doc[page_no - 1]
        text = normalise(page.get_text("text", sort=True))
        q = assess_quality(text)
        return NativePage(
            path=str(path), page_no=page_no, page_count=n, text=text,
            has_text_layer="no_text_layer" not in q["reasons"], quality=q,
            width_pt=float(page.rect.width), height_pt=float(page.rect.height),
        )
