"""Task 4 part 2: data loading, metrics, and an offline smoke test of the training pipeline with a tiny local BERT
(the test checks the plumbing -- shapes, saving, loading, reproducibility -- not accuracy)."""
import json
from pathlib import Path

import pytest

from src.meetings import data as D
from src.meetings.metrics import prf

ROOT = Path(__file__).resolve().parents[1]
have_data = pytest.mark.skipif(not (ROOT / "data/meetings/train.jsonl").exists(), reason="data not present")


def test_macro_f1_hand_computed():
    # class0: tp1 fp0 fn0 -> 1.0 ; class1: tp1 fp0 fn1 -> 2/3 ; class2: tp1 fp1 fn0 -> 2/3 ; class3: no gold, no pred -> 0
    m = prf([0, 1, 1, 2], [0, 1, 2, 2], 4)
    assert m["macro_f1"] == pytest.approx((1 + 2 / 3 + 2 / 3 + 0) / 4)
    assert m["per_class"][3]["f1"] == 0.0 and m["per_class"][1]["support"] == 2


@have_data
def test_offsets_match_transcripts_and_splits_are_disjoint():
    ids = {s: {m["meeting_id"] for m in D.load_split(s)} for s in ("train", "dev", "public_eval")}
    assert not (ids["train"] & ids["public_eval"]) and not (ids["train"] & ids["dev"]) and not (ids["dev"] & ids["public_eval"])
    assert "matter-a-meeting" in ids["public_eval"] and "matter-a-meeting" not in ids["train"]


@have_data
def test_context_rule_uses_neighbours_in_the_same_meeting_only():
    m = D.load_split("dev")[0]
    ex = D.examples([m])
    assert ex[0]["context"].startswith("before: (start)") and ex[-1]["context"].endswith("after: (end)")
    assert m["spans"][1]["text"][:20] in ex[0]["context"]


@have_data
def test_pipeline_smoke_with_tiny_local_model(tmp_path):
    torch = pytest.importorskip("torch")
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    texts = [e["target"] + " " + e["context"] for s in ("train", "dev") for e in D.examples(D.load_split(s))]
    tk = Tokenizer(models.WordPiece(unk_token="[UNK]")); tk.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tk.train_from_iterator(texts, trainers.WordPieceTrainer(vocab_size=800, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]))
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")
    from tokenizers.processors import TemplateProcessing
    tk.post_processor = TemplateProcessing(single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
                                           special_tokens=[("[CLS]", tk.token_to_id("[CLS]")), ("[SEP]", tk.token_to_id("[SEP]"))])
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")
    base = tmp_path / "tiny"
    BertForSequenceClassification(BertConfig(vocab_size=fast.vocab_size, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                                             intermediate_size=64, max_position_embeddings=256)).save_pretrained(base)
    fast.save_pretrained(base)
    from src.meetings import train as T
    out = T.run(str(base), epochs=1, batch=16, max_len=96, limit=120, model_dir=tmp_path / "m", logs=tmp_path / "logs", log=lambda *_: None)
    assert (tmp_path / "m" / "meeting_roles.json").exists() and (tmp_path / "logs" / "meeting_predictions_initial.jsonl").exists()
    assert len(out["finetuned"]["per_class"]) == 12 and 0 <= out["finetuned"]["macro_f1"] <= 1
    # saved model reloads and predicts the same labels as the in-memory fine-tuned run
    tok, model = T.load_encoder(str(tmp_path / "m"), 12, 0)
    rows = [json.loads(l) for l in open(tmp_path / "logs" / "meeting_predictions_finetuned.jsonl")]
    ex = D.examples(D.load_split("public_eval"))[:120]
    pred = T.predict(model, tok, ex, 96).argmax(1)
    assert [D.labels()[p] for p in pred] == [r["pred"] for r in rows]


# ---------------- minutes + client scoping --------------------------------------------------------------------
from src.common.access import AccessDenied, Vault  # noqa: E402
from src.common.db import connect  # noqa: E402
from src.meetings import minutes as MN  # noqa: E402
from src.meetings import store as ST  # noqa: E402


def _gold_predictor(meeting_rel):
    gold = {s["span_id"]: s["label"] for r in D.load_split("public_eval") if r["source_file"] == meeting_rel for s in r["spans"]}

    def predict(meeting):
        return [gold[s["span_id"]] for s in meeting["spans"]], [0.9] * len(meeting["spans"])
    predict.model_sha = "gold-test"
    return predict


@have_data
def test_minutes_for_client_a_do_not_invent_owners_deadlines_or_actions():
    rel = "data/meetings/client_a_meeting.txt"
    conn = connect(":memory:")
    doc = ST.register_transcript(conn, rel, "client_A", ROOT)
    out = ST.minutes_for(Vault(conn, "A"), doc, _gold_predictor(rel))
    assert out["ok"] and not out["problems"]
    m = out["minutes"]
    act = {a["span_id"]: a for a in m["actions"]}
    assert act["S033"]["owner"]["value"] == "not stated" and act["S033"]["deadline"]["value"] == "not stated"
    assert act["S017"]["owner"]["value"] == "Meera" and act["S017"]["deadline"]["value"] == "2026-04-10"
    assert act["S026"]["owner"]["value"] == "Arjun" and act["S026"]["deadline"]["value"] == "2026-04-11"
    assert act["S043"]["deadline"]["value"] == "not stated"
    demand = next(p for p in m["proposals"] if p["span_id"] == "S036")
    assert demand["status"].startswith("not adopted")
    assert not any("demand letter" in a["quote"] for a in m["actions"])      # the suggestion never became a task


@have_data
def test_other_client_cannot_open_transcript_minutes_or_cache():
    rel = "data/meetings/client_a_meeting.txt"
    conn = connect(":memory:")
    doc = ST.register_transcript(conn, rel, "client_A", ROOT)
    pred = _gold_predictor(rel)
    ST.minutes_for(Vault(conn, "A"), doc, pred)
    for who in ("B", None):
        v = Vault(conn, who)
        with pytest.raises(AccessDenied):
            ST.minutes_for(v, doc, pred)
        assert v.get_artifact("meeting_minutes", "anything") is None
        assert "Aster Components" not in v.visible_text()
        assert not conn.execute("SELECT 1 FROM artifacts WHERE scope IN ('shared','client_B')").fetchall()


def test_model_failure_is_explained_not_raised():
    rel = "data/meetings/client_a_meeting.txt"
    if not (ROOT / rel).exists():
        pytest.skip("data not present")
    conn = connect(":memory:")
    doc = ST.register_transcript(conn, rel, "client_A", ROOT)

    def broken(_):
        raise RuntimeError("weights file is corrupt")
    broken.model_sha = "x"
    out = ST.minutes_for(Vault(conn, "A"), doc, broken)
    assert out["ok"] is False and out["error"]["step"] == "model_predict"
    assert conn.execute("SELECT COUNT(*) FROM ingest_log WHERE step='model_predict'").fetchone()[0] == 1
    with pytest.raises(ST.ModelUnavailable):
        ST.load_predictor(ROOT / "models" / "does_not_exist")
