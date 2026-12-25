"""store.py -- keep a client's meeting transcript and generated minutes under that client's scope.

The transcript is registered like any client document (scope client_A / client_B), and the minutes and the model's
predictions are saved as scoped artifacts, so a Vault opened for another client (or for nobody) can neither open the
transcript nor read the minutes.  public_eval being an evaluation split does NOT make the transcript public."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..common.access import Vault
from ..common.db import dumps, log_event, next_doc_id, now_iso
from . import data as D
from . import minutes as MN

ROOT = Path(__file__).resolve().parents[2]


class ModelUnavailable(RuntimeError):
    pass


def register_transcript(conn, rel_path: str, scope: str, root: Path = ROOT) -> str:
    path = Path(root) / rel_path
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    row = conn.execute("SELECT doc_id FROM documents WHERE sha256=? AND scope=?", (sha, scope)).fetchone()
    if row:
        return row[0]
    text = raw.decode("utf8")
    with conn:
        doc_id = next_doc_id(conn, scope)
        conn.execute("INSERT INTO documents (doc_id, scope, sha256, filename, rel_path, source_format, doc_type, language, page_count,"
                     " family_id, version, registered_at) VALUES (?,?,?,?,?,'text','transcript','en',1,?,1,?)",
                     (doc_id, scope, sha, path.name, rel_path, doc_id, now_iso()))
        conn.execute("INSERT INTO pages (doc_id, page_no, category, language, method, text, trusted, extracted_at)"
                     " VALUES (?,?,?,?,?,?,1,?)", (doc_id, 1, "digital_text", "en", "native", text, now_iso()))
    return doc_id


def supplied_spans(rel_path: str) -> dict | None:
    """The supplied segmentation (boundaries only) for a transcript, taken from the meeting files; labels are NOT used."""
    for split in ("public_eval", "dev", "train"):
        for r in D.load_split(split, check_text=False):
            if r["source_file"].replace("\\", "/") == rel_path.replace("\\", "/"):
                return r
    return None


def load_predictor(model_dir):
    model_dir = Path(model_dir)
    if not (model_dir / "meeting_roles.json").exists():
        raise ModelUnavailable(f"no trained meeting model in {model_dir} (run: python -m src.meetings.train)")
    from . import train as T
    cfg = json.loads((model_dir / "meeting_roles.json").read_text(encoding="utf8"))
    tok, model = T.load_encoder(str(model_dir), len(cfg["labels"]), 0)
    names = cfg["labels"]

    def predict(meeting: dict):
        ex = D.examples([meeting])
        P = T.predict(model, tok, ex, cfg["max_len"])
        idx = P.argmax(1)
        return [names[i] for i in idx], [float(P[k, i]) for k, i in enumerate(idx)]
    predict.model_sha = hashlib.sha256((model_dir / "model.safetensors").read_bytes()).hexdigest()[:16] \
        if (model_dir / "model.safetensors").exists() else "unknown"
    return predict


def minutes_for(vault: Vault, doc_id: str, predictor, *, use_cache: bool = True) -> dict:
    """Minutes for one visible transcript.  Cache key = transcript bytes + model weights, saved under the client's scope."""
    doc = vault.get_document(doc_id)                       # raises AccessDenied for another client's transcript
    key = hashlib.sha256(f"{doc['sha256']}|{getattr(predictor, 'model_sha', 'x')}|minutes-v1".encode()).hexdigest()[:24]
    if use_cache and (hit := vault.get_artifact("meeting_minutes", key)):
        return dict(hit, from_cache=True)
    text = vault.get_page(doc_id, 1)["text"]
    meeting = supplied_spans(doc["rel_path"])
    if meeting is None:
        log_event(vault.conn, "error", "segmentation", f"no supplied spans for {doc['filename']}", doc_id=doc_id)
        return {"ok": False, "error": {"step": "segmentation", "message": f"no supplied spans for {doc['filename']}"}}
    meeting = dict(meeting, spans=[{k: v for k, v in s.items() if k != "label"} for s in meeting["spans"]])
    try:
        roles, conf = predictor(meeting)
    except Exception as e:                                  # model failed: limited, explained result
        log_event(vault.conn, "error", "model_predict", f"{type(e).__name__}: {e}", doc_id=doc_id)
        return {"ok": False, "error": {"step": "model_predict", "type": type(e).__name__, "message": str(e)}}
    m = MN.build(text, meeting["spans"], roles, conf, meeting["meeting_id"])
    problems = MN.verify(m, text)
    out = {"ok": not problems, "problems": problems, "minutes": m, "markdown": MN.to_markdown(m), "from_cache": False,
           "roles": [{"span_id": s["span_id"], "role": r, "confidence": round(c, 3)} for s, r, c in zip(meeting["spans"], roles, conf)]}
    vault.save_artifact("meeting_minutes", key, out, source_doc_ids=[doc_id])
    return out


if __name__ == "__main__":
    import argparse
    from ..common.db import connect
    ap = argparse.ArgumentParser(description="Generate Client A's minutes from the fine-tuned model's predicted roles.")
    ap.add_argument("--model", default=str(ROOT / "models" / "meeting_roles"))
    a = ap.parse_args()
    conn = connect(":memory:")
    rel = "data/meetings/client_a_meeting.txt"
    doc = register_transcript(conn, rel, "client_A")
    out = minutes_for(Vault(conn, "A"), doc, load_predictor(a.model))
    if not out["ok"]:
        raise SystemExit(f"minutes failed: {out.get('error') or out.get('problems')}")
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "minutes_client_A.md").write_text(out["markdown"], encoding="utf8")
    (ROOT / "logs" / "minutes_client_A.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    print(out["markdown"])
