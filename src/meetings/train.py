"""train.py -- fine-tune ONE compact pretrained encoder to give each supplied span one of the 12 roles.

  python -m src.meetings.train                      # BAAI/bge-small-en-v1.5 (already cached by the search work)
  python -m src.meetings.train --model distilbert-base-uncased --epochs 5

Design
  * same architecture, label map, spans and context rule for the INITIAL and the FINE-TUNED model; the initial model
    is the pretrained encoder + a freshly initialised 12-way head (seeded), i.e. the fine-tuned model's starting point.
  * trained on train.jsonl only; dev.jsonl picks the epoch (best dev macro-F1) -- the only tuning; public_eval.jsonl is
    read once at the end to score both models.  client_a_meeting.txt is in public_eval and is never trained on.
  * full fine-tuning (all encoder weights + head); class-weighted cross-entropy (weight ~ 1/sqrt(frequency)).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from . import data as D
from .metrics import confusions, prf

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "meeting_roles"
LOGS = ROOT / "logs"
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


def _torch():
    import torch
    return torch


def load_encoder(name: str, n_labels: int, seed: int):
    torch = _torch()
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    names = D.labels()
    torch.manual_seed(seed)                              # fixes the random head: initial model is reproducible
    model = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=n_labels, id2label=dict(enumerate(names)), label2id={n: i for i, n in enumerate(names)},
        ignore_mismatched_sizes=True)
    return tok, model


def encode(tok, ex: list[dict], max_len: int):
    return tok([e["target"] for e in ex], [e["context"] for e in ex], truncation="only_second", max_length=max_len,
               padding=True, return_tensors="pt")


def predict(model, tok, ex: list[dict], max_len: int = 192, batch: int = 32) -> np.ndarray:
    """Returns probabilities, shape (n, n_labels)."""
    torch = _torch()
    model.eval(); out = []
    order = sorted(range(len(ex)), key=lambda i: len(ex[i]["target"]) + len(ex[i]["context"]))
    with torch.no_grad():
        for k in range(0, len(order), batch):
            idx = order[k:k + batch]
            enc = encode(tok, [ex[i] for i in idx], max_len)
            out.append((idx, torch.softmax(model(**enc).logits, -1).numpy()))
    P = np.zeros((len(ex), out[0][1].shape[1]))
    for idx, p in out:
        P[idx] = p
    return P


def fit(model, tok, train, dev, *, epochs, lr, batch, max_len, seed, log):
    torch = _torch()
    from transformers import get_linear_schedule_with_warmup
    rng = random.Random(seed)
    n_labels = model.config.num_labels
    cnt = np.bincount([e["label"] for e in train], minlength=n_labels).clip(min=1)
    w = torch.tensor((cnt.max() / cnt) ** 0.5, dtype=torch.float32)
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(train) + batch - 1) // batch)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    best, best_state, hist = -1.0, None, []
    for ep in range(1, epochs + 1):
        model.train(); idx = list(range(len(train))); rng.shuffle(idx); t0 = time.perf_counter(); tot = 0.0
        for k in range(0, len(idx), batch):
            b = [train[i] for i in idx[k:k + batch]]
            enc = encode(tok, b, max_len)
            loss = lossf(model(**enc).logits, torch.tensor([e["label"] for e in b]))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(); tot += loss.item() * len(b)
        P = predict(model, tok, dev, max_len)
        m = prf([e["label"] for e in dev], P.argmax(1).tolist(), n_labels)["macro_f1"]
        hist.append({"epoch": ep, "train_loss": tot / len(train), "dev_macro_f1": m, "seconds": round(time.perf_counter() - t0, 1)})
        log(f"epoch {ep}/{epochs}  train loss {tot / len(train):.3f}  dev macro-F1 {m:.3f}  ({hist[-1]['seconds']} s)")
        if m > best:
            best, best_state = m, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return hist, best


def score(model, tok, ex, names, max_len, tag, meetings):
    P = predict(model, tok, ex, max_len); pred = P.argmax(1).tolist(); gold = [e["label"] for e in ex]
    m = prf(gold, pred, len(names)); m["confusions"] = confusions(gold, pred, names)
    rows = [{"meeting_id": e["meeting_id"], "span_id": e["span_id"], "gold": e["gold"], "pred": names[p], "confidence": round(float(P[i, p]), 4)}
            for i, (e, p) in enumerate(zip(ex, pred))]
    return m, rows


def run(model_name=DEFAULT_MODEL, epochs=4, lr=4e-5, batch=16, max_len=192, seed=0, model_dir=MODEL_DIR, logs=LOGS,
        limit=None, log=print) -> dict:
    torch = _torch(); torch.manual_seed(seed); np.random.seed(seed)
    names = D.labels()
    tr, dv, ev = (D.load_split(s) for s in ("train", "dev", "public_eval"))
    Xtr, Xdv, Xev = (D.examples(s) for s in (tr, dv, ev))
    if limit:
        Xtr, Xdv, Xev = Xtr[:limit], Xdv[:limit], Xev[:limit]
    tok, model = load_encoder(model_name, len(names), seed)
    t0 = time.perf_counter()
    init_m, init_rows = score(model, tok, Xev, names, max_len, "initial", ev)
    log(f"initial (untrained head) public_eval macro-F1 {init_m['macro_f1']:.3f}")
    hist, best = fit(model, tok, Xtr, Xdv, epochs=epochs, lr=lr, batch=batch, max_len=max_len, seed=seed, log=log)
    ft_m, ft_rows = score(model, tok, Xev, names, max_len, "finetuned", ev)
    log(f"fine-tuned public_eval macro-F1 {ft_m['macro_f1']:.3f}")
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_dir); tok.save_pretrained(model_dir)
    cfg = {"base_model": model_name, "epochs": epochs, "lr": lr, "batch": batch, "max_len": max_len, "seed": seed,
           "context": {"prev": D.PREV, "next": D.NEXT}, "best_dev_macro_f1": best, "train_spans": len(Xtr),
           "labels": names}
    (Path(model_dir) / "meeting_roles.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
    Path(logs).mkdir(exist_ok=True)
    for tag, rows in (("initial", init_rows), ("finetuned", ft_rows)):
        with open(Path(logs) / f"meeting_predictions_{tag}.jsonl", "w", encoding="utf8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    out = {"config": cfg, "history": hist, "initial": init_m, "finetuned": ft_m, "names": names,
           "seconds": round(time.perf_counter() - t0, 1)}
    (Path(logs) / "meeting_roles.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    (Path(logs) / "meeting_roles.md").write_text(report(out), encoding="utf8")
    return out


def report(o: dict) -> str:
    n, c = o["names"], o["config"]
    L = ["# Meeting role classifier: initial vs fine-tuned (public_eval, 10 meetings)", "",
         f"- encoder `{c['base_model']}`, {c['train_spans']} training spans, {c['epochs']} epochs max, lr {c['lr']}, batch {c['batch']}, "
         f"context = previous {c['context']['prev']} + next {c['context']['next']} spans; epoch chosen on dev (best dev macro-F1 {c['best_dev_macro_f1']:.3f})",
         f"- **macro-F1  initial {o['initial']['macro_f1']:.3f}  ->  fine-tuned {o['finetuned']['macro_f1']:.3f}**  "
         f"(micro-F1/accuracy {o['initial']['micro_f1']:.3f} -> {o['finetuned']['micro_f1']:.3f})", "",
         "| role | spans | initial P | R | F1 | fine-tuned P | R | F1 |", "|---|---|---|---|---|---|---|---|"]
    for i, name in enumerate(n):
        a, b = o["initial"]["per_class"][i], o["finetuned"]["per_class"][i]
        L.append(f"| {name} | {a['support']} | {a['precision']:.2f} | {a['recall']:.2f} | {a['f1']:.2f} | {b['precision']:.2f} | {b['recall']:.2f} | {b['f1']:.2f} |")
    L += ["", "Most frequent fine-tuned confusions (gold -> predicted, count): " +
          "; ".join(f"{a}->{b} {k}" for a, b, k in o["finetuned"]["confusions"]), "",
          "Dev macro-F1 by epoch: " + ", ".join(f"{h['epoch']}: {h['dev_macro_f1']:.3f}" for h in o["history"])]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL); ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=4e-5); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=192); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: use only the first N spans of each split")
    a = ap.parse_args()
    print(report(run(a.model, a.epochs, a.lr, a.batch, a.max_len, a.seed, limit=a.limit)))
