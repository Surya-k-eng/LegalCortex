"""data.py -- load the supplied meeting spans and build the model input (span + surrounding context).

Context rule (identical for the initial and the fine-tuned model):
    target  = "<speaker>: <span text>"
    context = "before: <previous 2 spans> | after: <next span>"      (spans of the SAME meeting, in order)
Earlier spans show what was proposed; the next span shows whether it was accepted, rejected or dated.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MEET = ROOT / "data" / "meetings"
PREV, NEXT = 2, 1


def labels() -> list[str]:
    sch = json.loads((MEET / "label_schema.json").read_text(encoding="utf8"))
    return [x["name"] for x in sorted(sch["labels"], key=lambda x: x["id"])]


def load_split(name: str, root: Path = ROOT, check_text: bool = True) -> list[dict]:
    rows = [json.loads(l) for l in open(MEET / f"{name}.jsonl", encoding="utf8") if l.strip()]
    if check_text:                                      # offsets are code points into the transcript
        for r in rows:
            t = open(root / r["source_file"], encoding="utf8", newline="").read()
            for s in r["spans"]:
                if t[s["offset_start"]:s["offset_end"]] != s["text"]:
                    raise ValueError(f"{r['meeting_id']} {s['span_id']}: offsets do not match the transcript")
    return rows


def _clip(s: str, n: int = 220) -> str:
    return s if len(s) <= n else s[:n] + "..."


def examples(meetings: list[dict], prev: int = PREV, nxt: int = NEXT) -> list[dict]:
    lab = {n: i for i, n in enumerate(labels())}
    out = []
    for m in meetings:
        sp = m["spans"]
        for i, s in enumerate(sp):
            before = " ".join(f"{x['speaker']}: {_clip(x['text'])}" for x in sp[max(0, i - prev):i]) or "(start)"
            after = " ".join(f"{x['speaker']}: {_clip(x['text'])}" for x in sp[i + 1:i + 1 + nxt]) or "(end)"
            out.append({"meeting_id": m["meeting_id"], "span_id": s["span_id"], "turn_id": s["turn_id"],
                        "target": f"{s['speaker']}: {s['text']}", "context": f"before: {before} | after: {after}",
                        "label": lab.get(s.get("label"), -1), "gold": s.get("label")})
    return out
