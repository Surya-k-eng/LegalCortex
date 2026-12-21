"""Task 1 OCR check: character error rate on the two synthetic scans.

Run from project root:  python eval/ocr_cer.py
Uses data/references/ocr_ground_truth.jsonl (reference text rendered into the scans).
Normalisation (applied identically to prediction and reference): Unicode NFC,
collapse all whitespace to single spaces.  Exact CER is reported too.
Also reports whether amounts and negations survived.
"""
import json, re, sys, unicodedata
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rapidfuzz.distance import Levenshtein
from src.ingest.ingest import ingest_page, _checks

def nfc(s): return unicodedata.normalize("NFC", s)
def ws(s):  return re.sub(r"\s+", " ", nfc(s)).strip()
def cer(h, r): return Levenshtein.distance(h, r) / len(r)

rows = []
for line in open("data/references/ocr_ground_truth.jsonl", encoding="utf8"):
    ref = json.loads(line)
    path = "data/" + ref["path"].split("data/", 1)[1]
    rec = ingest_page(path, ref["page"], ref["language"])
    hyp, gold = rec["text"], ref["reference_text"]
    hc, gc = _checks(hyp), _checks(gold)
    rows.append({
        "document_id": ref["document_id"], "category": rec["category"], "method": rec["method"],
        "ocr_lang": (rec["ocr"] or {}).get("lang"), "ref_chars": len(gold),
        "cer_exact": round(cer(nfc(hyp), nfc(gold)), 5),
        "cer_ws_normalised": round(cer(ws(hyp), ws(gold)), 5),
        "mean_confidence": (rec["ocr"] or {}).get("mean_confidence"),
        "amounts_ok": hc["amounts"] == gc["amounts"],
        "negations_ok": len(hc["negations"]) == len(gc["negations"]),
        "ref_amounts": gc["amounts"], "got_amounts": hc["amounts"],
    })
for r in rows: print(json.dumps(r, ensure_ascii=False))
print(f"\nsample size: {len(rows)} pages")
Path("logs").mkdir(exist_ok=True)
Path("logs/ocr_cer.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
