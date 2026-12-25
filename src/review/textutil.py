"""textutil.py -- sentence spans and light normalisation shared by the payment extractor and the claim checker.

Offsets always point into the page text exactly as stored in the database (Vault.get_page()['text']), so a
click on a table cell can highlight the sentence at [start, end) on that page.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_LABEL = re.compile(r"(?m)^[ \t]*[A-Z]{1,2}\d{1,3}\.[ \t]+")          # paragraph labels such as 'P2.' / 'R4.'
_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]
AMOUNT = re.compile(r"(?:INR|Rs\.?|₹)\s*(\d+(?:,\d+)*(?:\.\d+)?)")
DATE = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(" + "|".join(m.capitalize() for m in MONTHS) + r")\s+(\d{4})\b", re.I)


@dataclass(frozen=True)
class Sentence:
    start: int
    end: int
    text: str


def norm(s: str) -> str:
    """NFKC (ligatures -> letters), lower-case, whitespace collapsed.  Used only for comparing, never for offsets."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip().lower()


def sentences(page: str) -> list[Sentence]:
    cuts = {0, len(page)}
    cuts |= {m.end() for m in _LABEL.finditer(page)}                  # a label ends one sentence and starts the next
    cuts |= {m.start() for m in _LABEL.finditer(page)}
    cuts |= {m.end() for m in _BOUNDARY.finditer(page)}
    pts = sorted(cuts)
    out = []
    for a, b in zip(pts, pts[1:]):
        raw = page[a:b]
        t = raw.strip()
        if not t or re.fullmatch(r"[A-Z]{1,2}\d{1,3}\.", t):
            continue
        lead = len(raw) - len(raw.lstrip())
        out.append(Sentence(a + lead, a + lead + len(t), t))
    return out


def amounts(text: str) -> list[int]:
    return [int(float(m.group(1).replace(",", ""))) for m in AMOUNT.finditer(unicodedata.normalize("NFKC", text))]


def dates(text: str) -> list[str]:
    out = []
    for m in DATE.finditer(unicodedata.normalize("NFKC", text)):
        out.append(f"{int(m.group(3)):04d}-{MONTHS.index(m.group(2).lower()) + 1:02d}-{int(m.group(1)):02d}")
    return out
