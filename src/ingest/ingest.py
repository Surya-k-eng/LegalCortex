"""ingest.py  --  the single entry point for turning ONE PDF page into text.

It uses two readers:
    native_reader.py   copies the PDF's own text layer (digital text)
    ocr_reader.py      reads the page image with Tesseract (English / Hindi)

Decision rule (per page):
    1. Try native text.  If it exists AND passes the quality check -> use it.
    2. If it is empty or corrupted (e.g. legacy-font Hindi) -> OCR the page.
    3. If OCR is unavailable -> return the native text flagged trusted=False.
    Nothing here ever raises on a bad file: failures come back as a record with
    an "error" naming the step that failed.

OUTPUT SCHEMA (one dict per page, JSON-serialisable)
{
  "schema_version": "1.0",
  "file":     {"path", "filename", "sha256", "page_count"},
  "page_no":  1-based page number as a PDF viewer counts it,
  "category": "digital_text" | "ocr_text" | "hindi_text",
                 digital_text = English text copied from the PDF text layer
                 ocr_text     = English text read by OCR
                 hindi_text   = Hindi text (by native copy OR OCR; see "method")
  "language": "en" | "hi",
  "method":   "native" | "ocr",
  "text":     the full text of that page,
  "trusted":  False if the text is known/suspected to be unreliable,
  "quality":  {...native text-layer quality metrics + reasons...},
  "ocr":      {"lang", "mean_confidence", "dpi", "word_count"} or null,
  "checks":   {"amounts": [...], "negations": [...]}   # meaning-critical tokens
  "warnings": [...],
  "error":    null or {"step", "type", "message"}
}

Run from the project root:
    python -m src.ingest.ingest data/raw_pdfs/controlled_ocr_hi_scan.pdf 1
    python -m src.ingest.ingest --required          # all 4 sample pages + 5 client PDFs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from .native_reader import devanagari_ratio, read_native_page
from .ocr_reader import OCRUnavailable, ocr_page

SCHEMA_VERSION = "1.0"

_AMOUNT = re.compile(
    r"(?:INR|Rs\.?|₹)\s*\d+(?:,\d+)*(?:\.\d+)?"
    r"|\d+(?:,\d+)*(?:\.\d+)?\s*(?:रुपये|रुपए)")
_NEG = re.compile(r"\b(?:not|no|never|none|nor)\b|नहीं|न ही", re.IGNORECASE)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _checks(text: str) -> dict:
    return {"amounts": [re.sub(r"\s+", " ", m.group(0)).strip() for m in _AMOUNT.finditer(text)],
            "negations": [m.group(0) for m in _NEG.finditer(text)]}


def _category(language: str, method: str) -> str:
    if language == "hi":
        return "hindi_text"
    return "digital_text" if method == "native" else "ocr_text"


def _record(path, page_no, page_count, sha, *, language="en", method="native",
            text="", trusted=True, quality=None, ocr=None, warnings=None, error=None):
    return {
        "schema_version": SCHEMA_VERSION,
        "file": {"path": str(path), "filename": Path(path).name,
                 "sha256": sha, "page_count": page_count},
        "page_no": page_no,
        "category": _category(language, method) if (text or not error) else None,
        "language": language,
        "method": method,
        "text": text,
        "trusted": trusted and not error,
        "quality": quality or {},
        "ocr": ocr,
        "checks": _checks(text),
        "warnings": warnings or [],
        "error": error,
    }


def _err(step: str, e: Exception) -> dict:
    return {"step": step, "type": type(e).__name__, "message": str(e)}


def _ocr_auto(path: str, page_no: int):
    """Language unknown and no text layer: try English, then Hindi+English,
    keep the better-looking result (higher confidence)."""
    en = ocr_page(path, page_no, "en")
    if devanagari_ratio(en.text) < 0.05 and en.mean_confidence >= 75:
        return en
    try:
        hi = ocr_page(path, page_no, "eng+hin")
    except OCRUnavailable:
        return en
    return hi if hi.mean_confidence > en.mean_confidence else en


def ingest_page(path: str, page_no: int, language: str = "auto") -> dict:
    """Extract one page. language: 'auto' | 'en' | 'hi'. Never raises on file problems."""
    path = str(path)
    warnings: list[str] = []

    # --- step 1: open + hash -------------------------------------------------
    try:
        sha = sha256_file(path)
        native = read_native_page(path, page_no)
    except Exception as e:
        return _record(path, page_no, 0, None, language=language if language != "auto" else "en",
                       error=_err("open_pdf", e), warnings=["could not open or read the file"])

    # --- step 2: decide language --------------------------------------------
    if language == "auto":
        lang = "hi" if devanagari_ratio(native.text) > 0.3 else "en"
    else:
        lang = language

    # --- step 3: native text if it is trustworthy ---------------------------
    if native.quality["ok"]:
        return _record(path, page_no, native.page_count, sha, language=lang, method="native",
                       text=native.text.strip(), quality=native.quality)

    reasons = native.quality["reasons"]
    warnings.append(f"native text rejected: {', '.join(reasons)}")

    # --- step 4: fall back to OCR -------------------------------------------
    try:
        if language == "auto" and "no_text_layer" in reasons:
            res = _ocr_auto(path, page_no)
        else:
            res = ocr_page(path, page_no, lang)
    except OCRUnavailable as e:
        warnings.append("OCR unavailable; returning native text marked untrusted"
                        if native.text.strip() else "OCR unavailable and no native text")
        return _record(path, page_no, native.page_count, sha, language=lang, method="native",
                       text=native.text.strip(), trusted=False, quality=native.quality,
                       warnings=warnings, error=_err("ocr", e))
    except Exception as e:
        return _record(path, page_no, native.page_count, sha, language=lang, method="ocr",
                       quality=native.quality, warnings=warnings, error=_err("ocr", e))

    out_lang = "hi" if devanagari_ratio(res.text) > 0.3 else ("hi" if lang == "hi" else "en")
    ocr_meta = {"lang": res.lang, "mean_confidence": res.mean_confidence,
                "dpi": res.dpi, "word_count": len(res.words)}
    trusted = res.mean_confidence >= 60
    if not trusted:
        warnings.append(f"low OCR confidence ({res.mean_confidence})")
    if not res.text.strip():
        warnings.append("OCR returned no text")
        trusted = False
    return _record(path, page_no, native.page_count, sha, language=out_lang, method="ocr",
                   text=res.text, trusted=trusted, quality=native.quality,
                   ocr=ocr_meta, warnings=warnings)


# --------------------------------------------------------------------------
# Batch: exactly the pages the assignment names (data/required_inputs.json)
# --------------------------------------------------------------------------
def ingest_required(root: str | Path = ".",
                    required_json: str = "data/required_inputs.json") -> list[dict]:
    root = Path(root)
    req = json.loads((root / required_json).read_text(encoding="utf8"))
    out: list[dict] = []
    for s in req["pdf_processing_samples"]:
        for pg in s["pages"]:
            out.append(ingest_page(str(root / s["path"]), pg, s.get("language", "auto")))
    cf = req["client_files"]
    for client in ("client_a", "client_b"):
        for p in cf[client]:
            out.append(ingest_page(str(root / p), 1, "en"))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Extract text from one PDF page.")
    ap.add_argument("pdf", nargs="?")
    ap.add_argument("page", nargs="?", type=int, default=1)
    ap.add_argument("--lang", default="auto", choices=["auto", "en", "hi"])
    ap.add_argument("--required", action="store_true",
                    help="process all pages named in data/required_inputs.json")
    ap.add_argument("--out", default=None, help="write JSON here")
    a = ap.parse_args(argv)

    if a.required:
        result = ingest_required()
    elif a.pdf:
        result = ingest_page(a.pdf, a.page, a.lang)
    else:
        ap.error("give a PDF and page, or --required")

    blob = json.dumps(result, ensure_ascii=False, indent=2)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(blob, encoding="utf8")
        print(f"wrote {a.out}")
    else:
        sys.stdout.buffer.write(blob.encode("utf8") + b"\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
