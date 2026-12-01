import json

import pytest

from verbex_train.realdata import multiwoz, squad


def _span_text(rec, key):
    s, e = rec["labels"][key]["span"]
    return rec["text"].encode("utf-8")[s:e].decode("utf-8")


def test_squad_spans_are_byte_exact_and_unanswerable_is_null(tmp_path):
    pa = pytest.importorskip("pyarrow")  # optional extra: pip install -e training[real]
    pq = pytest.importorskip("pyarrow.parquet")
    ctx = "Zoë moved to Montréal in 1998. She founded Café Nord."
    rows = [
        {"context": ctx, "question": "Where did Zoë move?", "answers": {"text": ["Montréal"], "answer_start": [ctx.index("Montréal")]}},
        {"context": ctx, "question": "What did she found?", "answers": {"text": ["Café Nord"], "answer_start": [ctx.index("Café Nord")]}},
        {"context": ctx, "question": "When did she die?", "answers": {"text": [], "answer_start": []}},
        {"context": ctx, "question": "Bad offset?", "answers": {"text": ["Nord"], "answer_start": [0]}},
    ]
    p = tmp_path / "s.parquet"
    pq.write_table(pa.Table.from_pylist(rows), p)
    (rec,) = squad(str(p))
    by_q = {rec["schema"]["properties"][k]["description"]: k for k in rec["labels"]}
    assert _span_text(rec, by_q["Where did Zoë move?"]) == "Montréal"
    assert _span_text(rec, by_q["What did she found?"]) == "Café Nord"
    assert rec["labels"][by_q["When did she die?"]] is None
    assert rec["labels"][by_q["Bad offset?"]] == {"ignore": True}


def test_multiwoz_state_to_labels(tmp_path):
    schema = [{"service_name": "hotel", "slots": [
        {"name": "hotel-area", "is_categorical": True, "possible_values": ["centre", "north"], "description": "area of the hotel"},
        {"name": "hotel-name", "is_categorical": False, "description": "name of the hotel"},
        {"name": "hotel-stars", "is_categorical": True, "possible_values": ["3", "4"], "description": "star rating"},
        {"name": "hotel-phone", "is_categorical": False, "description": "phone number of the hotel"}]}]
    u1 = "I want a hotel in the center called the Gonville Hotel."
    turns = [
        {"speaker": "USER", "utterance": u1, "frames": [{"service": "hotel",
            "slots": [{"slot": "hotel-name", "start": u1.index("Gonville"), "exclusive_end": u1.index(" Hotel."), "value": "gonville"}],
            "state": {"slot_values": {"hotel-area": ["centre"], "hotel-name": ["gonville"], "hotel-stars": ["dontcare"]}}}]},
        {"speaker": "SYSTEM", "utterance": "Its phone is 01223.", "frames": [{"service": "hotel", "slots": []}]},
    ]
    (tmp_path / "train").mkdir()
    (tmp_path / "schema.json").write_text(json.dumps(schema))
    (tmp_path / "train" / "dialogues_001.json").write_text(json.dumps([{"services": ["hotel"], "turns": turns}]))
    (rec,) = multiwoz(str(tmp_path), "train")
    assert rec["text"].startswith("User: I want")
    assert set(rec["schema"]["properties"]) == {"hotel-area", "hotel-name", "hotel-stars"}  # phone never in a state
    assert rec["labels"]["hotel-area"] == {"choice": "centre"}  # canonical value although the text says "center"
    assert _span_text(rec, "hotel-name") == "Gonville"
    assert rec["labels"]["hotel-stars"] == {"ignore": True}  # dontcare


def test_multiwoz_null_enum_keep_drops_absent_categorical_slots(tmp_path):
    schema = [{"service_name": "hotel", "slots": [
        {"name": "hotel-area", "is_categorical": True, "possible_values": ["centre", "north"], "description": "area"},
        {"name": "hotel-parking", "is_categorical": True, "possible_values": ["yes", "no"], "description": "parking"},
        {"name": "hotel-name", "is_categorical": False, "description": "name"}]}]
    u = "A hotel in the north please."
    turns = [
        {"speaker": "USER", "utterance": u, "frames": [{"service": "hotel", "slots": [],
            "state": {"slot_values": {"hotel-area": ["north"]}}}]},
        {"speaker": "SYSTEM", "utterance": "Sure.", "frames": [{"service": "hotel", "slots": []}]},
        {"speaker": "USER", "utterance": "Any with parking?", "frames": [{"service": "hotel", "slots": [],
            "state": {"slot_values": {"hotel-area": ["north"], "hotel-parking": ["yes"], "hotel-name": ["x"]}}}]},
    ]
    (tmp_path / "train").mkdir()
    (tmp_path / "schema.json").write_text(json.dumps(schema))
    (tmp_path / "train" / "dialogues_001.json").write_text(json.dumps([{"services": ["hotel"], "turns": turns}]))
    full = multiwoz(str(tmp_path), "train")
    assert all("hotel-parking" in r["labels"] for r in full)
    kept = multiwoz(str(tmp_path), "train", null_enum_keep=0.0)
    first = next(r for r in kept if "parking" not in r["text"])
    assert "hotel-parking" not in first["schema"]["properties"]  # absent categorical slot dropped
    assert first["labels"]["hotel-name"] is None  # absent free-text slots are kept
    assert first["labels"]["hotel-area"] == {"choice": "north"}


def test_augment_enums_keeps_gold_and_compiles():
    import json
    import random

    from verbex_train.data import augment_enums, compile_plan
    from verbex_train.synth import VOCAB

    rec = {
        "text": "a cheap place in the north",
        "schema": {"type": "object", "properties": {
            "price": {"type": "string", "enum": ["cheap", "moderate", "expensive"]},
            "area": {"type": "string", "enum": ["centre", "east", "north", "south", "west"]},
            "name": {"type": "string"},
        }},
        "labels": {"price": {"choice": "cheap"}, "area": None, "name": None},
    }
    before = json.dumps(rec, sort_keys=True)
    rng = random.Random(3)
    changed = 0
    for _ in range(200):
        out = augment_enums(rec, rng, VOCAB, 1.0)
        price = out["schema"]["properties"]["price"]["enum"]
        area = out["schema"]["properties"]["area"]["enum"]
        assert "cheap" in price and len(area) >= 2
        assert len(set(price)) == len(price) and len(set(area)) == len(area)
        assert out["labels"] == rec["labels"] and out["schema"]["properties"]["name"] == {"type": "string"}
        changed += price != ["cheap", "moderate", "expensive"]
        compile_plan(out["schema"])
    assert changed > 100
    assert json.dumps(rec, sort_keys=True) == before  # input not mutated
    assert augment_enums(rec, random.Random(0), VOCAB, 0.0)["schema"] == rec["schema"]
