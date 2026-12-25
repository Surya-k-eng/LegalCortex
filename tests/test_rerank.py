"""Tests for Task 3: dataset rules, no leakage from the public evaluation, solver sanity, frozen-model behaviour."""
import json
from pathlib import Path

import numpy as np
import pytest

from src.rerank import model as M
from src.rerank.train import PAIRS, load_pairs, rank_metrics
from src.search.evaluate import load_refs

ROOT = Path(__file__).resolve().parents[1]
needs_data = pytest.mark.skipif(not PAIRS.exists(), reason="data/training/pairs.jsonl not present")


@needs_data
def test_dataset_meets_assignment_minimums():
    rows = load_pairs()
    assert len(rows) >= 60
    qs = {r["question_id"] for r in rows}
    assert len(qs) >= 10
    train = [r for r in rows if r["role"] == "train"]; val = [r for r in rows if r["role"] == "validation"]
    assert len({r["case_family_id"] for r in train if r["label"] == 1}) >= 5
    assert len({r["question_id"] for r in val}) >= 3 and len({r["case_family_id"] for r in val if r["label"] == 1}) >= 2
    for q in qs:                                   # every question has a relevant passage and a hard negative
        lab = [r["label"] for r in rows if r["question_id"] == q]
        assert 1 in lab and 0 in lab


@needs_data
def test_validation_families_are_disjoint_from_training_families():
    rows = load_pairs()
    t = {r["case_family_id"] for r in rows if r["role"] == "train"}
    v = {r["case_family_id"] for r in rows if r["role"] == "validation"}
    assert not (t & v)


@needs_data
def test_no_public_case_or_reference_in_training():
    rows = load_pairs()
    splits = {json.loads(l)["document_id"]: json.loads(l)["split"] for l in open(ROOT / "data/clean_corpus/splits.jsonl")}
    assert all(splits[r["document_id"]] == "train" for r in rows)            # never dev / public_eval / shared reference
    refs = [x for v in load_refs().values() for x in v]
    for r in rows:
        for x in refs:
            if r["document_id"] == x["document_id"]:
                ov = min(r["char_end"], x["offset_end"]) - max(r["char_start"], x["offset_start"])
                assert ov <= 0, f"{r['passage_id']} overlaps a public reference passage"


def test_pointwise_and_pairwise_learn_a_separating_direction():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 3)); y = (X[:, 0] + 0.1 * rng.normal(size=80) > 0).astype(int)
    q = [f"q{i // 10}" for i in range(80)]
    for cfg in M.CONFIGS:
        m = M.fit(cfg, X, y, q)
        assert m["weights"][0] > abs(m["weights"][1]) and m["weights"][0] > abs(m["weights"][2])


def test_rank_metrics_hand_computed():
    s = np.array([0.1, 0.9, 0.5, 0.2]); lab = np.array([1, 0, 1, 0]); q = ["a"] * 4
    r = rank_metrics(s, lab, q)                    # order: idx1(neg), idx2(pos) -> first hit at rank 2
    assert r["mrr@5"] == pytest.approx(0.5) and r["recall@5"] == pytest.approx(1.0)


def test_save_load_roundtrip_and_sha(tmp_path):
    f = tmp_path / "p.jsonl"; f.write_text("x")
    X = np.random.default_rng(1).normal(size=(20, 3)); y = np.array([0, 1] * 10); q = ["a"] * 10 + ["b"] * 10
    m = M.fit("pointwise", X, y, q)
    M.save(m, tmp_path / "m.json", training_file=f, n_pairs=20, n_questions=2)
    m2 = M.load(tmp_path / "m.json")
    assert m2["frozen"] and m2["trained_on"]["sha256"] == M.sha256_file(f)
    assert np.allclose(M.score(m, X), M.score(m2, X))
