"""metrics.py -- per-role precision / recall / F1 and macro-F1 (each of the 12 roles weighs the same).

F1 = 2*TP / (2*TP + FP + FN); a role with no gold spans and no predictions scores 0 (declared 'undefined -> 0')."""
from __future__ import annotations

import numpy as np


def prf(gold: list[int], pred: list[int], n_labels: int) -> dict:
    g, p = np.asarray(gold), np.asarray(pred)
    per = []
    for c in range(n_labels):
        tp = int(((g == c) & (p == c)).sum()); fp = int(((g != c) & (p == c)).sum()); fn = int(((g == c) & (p != c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        per.append({"precision": prec, "recall": rec, "f1": f1, "support": int((g == c).sum()), "predicted": int((p == c).sum()),
                    "tp": tp, "fp": fp, "fn": fn})
    return {"per_class": per, "macro_f1": float(np.mean([x["f1"] for x in per])),
            "micro_f1": float((g == p).mean()) if len(g) else 0.0}


def confusions(gold, pred, names, top=8) -> list[tuple[str, str, int]]:
    from collections import Counter
    c = Counter((names[a], names[b]) for a, b in zip(gold, pred) if a != b)
    return [(a, b, n) for (a, b), n in c.most_common(top)]
