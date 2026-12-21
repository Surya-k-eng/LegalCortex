"""OCR reader (Tesseract) for ONE PDF page, English or Hindi.

Renders the page to an image with PyMuPDF, runs Tesseract and returns text,
mean confidence and word boxes (converted back to PDF points so a UI can
highlight the spot on the original page).

Setup
  Linux:   sudo apt install tesseract-ocr tesseract-ocr-eng tesseract-ocr-hin
  Windows: install the UB-Mannheim build and tick "Hindi" in the language list.
Override locations with env vars TESSERACT_CMD and TESSDATA_PREFIX if needed.
"""
from __future__ import annotations

import io
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image, ImageOps

from .native_reader import normalise

# Hindi pages usually contain Latin text too (reference numbers, English terms).
# "eng+hin" (English first) measured better than "hin" on the supplied Hindi scan.
LANG_MAP = {"en": "eng", "hi": "eng+hin"}
_WIN_DEFAULT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


class OCRUnavailable(RuntimeError):
    """Tesseract or a needed language pack is missing."""


def _configure() -> None:
    cmd = os.environ.get("TESSERACT_CMD")
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
    elif not shutil.which("tesseract") and Path(_WIN_DEFAULT).exists():
        pytesseract.pytesseract.tesseract_cmd = _WIN_DEFAULT


def available_languages() -> list[str]:
    _configure()
    try:
        return pytesseract.get_languages(config="")
    except Exception as e:  # tesseract not installed / not on PATH
        raise OCRUnavailable(
            "Tesseract not found. Install it and add it to PATH, or set TESSERACT_CMD. "
            f"({e})") from e


@dataclass
class OCRPage:
    path: str
    page_no: int
    lang: str                       # tesseract code used, e.g. 'eng', 'hin'
    text: str
    mean_confidence: float          # 0-100, words only
    words: list[dict] = field(default_factory=list)   # {text, conf, bbox_pt}
    dpi: int = 300


def _render(path: str, page_no: int, dpi: int) -> tuple[Image.Image, float]:
    with pymupdf.open(path) as doc:
        if not 1 <= page_no <= doc.page_count:
            raise ValueError(f"page {page_no} out of range 1..{doc.page_count} for {path}")
        pix = doc[page_no - 1].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
    return ImageOps.autocontrast(img.convert("L")), dpi / 72.0


def ocr_page(path: str, page_no: int, language: str = "en", dpi: int = 300) -> OCRPage:
    """OCR one page. language: 'en', 'hi', or a tesseract code such as 'hin+eng'."""
    lang = LANG_MAP.get(language, language)
    have = available_languages()
    missing = [l for l in lang.split("+") if l not in have]
    if missing:
        raise OCRUnavailable(
            f"Tesseract language pack(s) missing: {missing}. Installed: {have}. "
            "Install the pack (e.g. tesseract-ocr-hin) or set TESSDATA_PREFIX.")

    img, scale = _render(path, page_no, dpi)
    cfg = "--oem 1 --psm 6"
    data = pytesseract.image_to_data(img, lang=lang, config=cfg,
                                     output_type=pytesseract.Output.DICT)
    text = pytesseract.image_to_string(img, lang=lang, config=cfg)

    words, confs = [], []
    for i, w in enumerate(data["text"]):
        if not w.strip():
            continue
        conf = float(data["conf"][i])
        if conf < 0:
            continue
        x, y, ww, hh = (data[k][i] for k in ("left", "top", "width", "height"))
        words.append({"text": w, "conf": conf,
                      "bbox_pt": [round(x / scale, 1), round(y / scale, 1),
                                  round((x + ww) / scale, 1), round((y + hh) / scale, 1)]})
        confs.append(conf)

    text = normalise(text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{2,}", "\n", text).strip()   # Tesseract adds blank lines between paragraphs
    return OCRPage(path=str(path), page_no=page_no, lang=lang, text=text,
                   mean_confidence=round(sum(confs) / len(confs), 1) if confs else 0.0,
                   words=words, dpi=dpi)
