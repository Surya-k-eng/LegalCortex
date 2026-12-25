"""model.py -- a small linear reranker, trained two ways that differ in ONE thing: the loss.

  pointwise : each (question, passage) pair is a labelled example;           logistic loss on  w.x + b
  pairwise  : each (relevant, irrelevant) pair of the SAME question is an example; logistic loss on  w.(x_pos - x_neg)

Same features, same L2 strength, same solver (Newton / IRLS), same standardisation.  Nothing is tuned on the
validation questions: the L2 strength is fixed in advance.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .features import FEATURES

L2 = 1.0
CONFIGS = ("pointwise", "pairwise")


def _newton(X: np.ndarray, y: np.ndarray, l2: float = L2, iters: int = 100, bias: bool = False) -> np.ndarray:
    """Minimise  sum log(1+exp(-y * X w)) + l2/2 * |w_without_last_bias|^2  ; y in {-1,+1}.  Returns w."""
    n, d = X.shape
    w = np.zeros(d)
    reg = np.full(d, l2)
    if bias:
        reg[-1] = 0.0                                  # the bias column is never penalised
    for _ in range(iters):
        z = np.clip(y * (X @ w), -30, 30)
        p = 1.0 / (1.0 + np.exp(z))                    # = sigmoid(-z)
        g = -(X.T @ (y * p)) + reg * w
        s = p * (1 - p)
        H = (X * s[:, None]).T @ X + np.diag(reg) + 1e-9 * np.eye(d)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-10:
            break
    return w


def fit(config: str, X: np.ndarray, labels: np.ndarray, qids: list[str], l2: float = L2) -> dict:
    """X: raw features (rows = pairs).  Returns a model dict (standardisation + weights)."""
    if config not in CONFIGS:
        raise ValueError(config)
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = (X - mu) / sd
    if config == "pointwise":
        A = np.hstack([Z, np.ones((len(Z), 1))]); y = np.where(labels == 1, 1.0, -1.0)
        w = _newton(A, y, l2, bias=True); weights, bias = w[:-1], float(w[-1])
    else:
        rows = []
        for q in sorted(set(qids)):
            idx = [k for k, qq in enumerate(qids) if qq == q]
            pos = [k for k in idx if labels[k] == 1]; neg = [k for k in idx if labels[k] == 0]
            rows += [Z[p] - Z[n] for p in pos for n in neg]
        if not rows:
            raise ValueError("pairwise needs at least one question with a positive and a negative")
        D = np.array(rows)
        w = _newton(D, np.ones(len(D)), l2); weights, bias = w, 0.0
    return {"config": config, "features": FEATURES, "mean": mu.tolist(), "std": sd.tolist(),
            "weights": weights.tolist(), "bias": bias, "l2": l2}


def score(model: dict, X: np.ndarray) -> np.ndarray:
    Z = (np.atleast_2d(X) - np.array(model["mean"])) / np.array(model["std"])
    return Z @ np.array(model["weights"]) + model["bias"]


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(model: dict, path, *, training_file, n_pairs: int, n_questions: int) -> None:
    model = dict(model, trained_on={"file": str(training_file), "sha256": sha256_file(training_file),
                                    "pairs": n_pairs, "questions": n_questions}, frozen=True)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(model, indent=2), encoding="utf8")


def load(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf8"))
