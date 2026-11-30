"""Python <-> Rust parity: patching, hashing, schema compilation, export spec."""

import json
import pathlib
import random

import torch

from verbex_train.align import align
from verbex_train.data import TOY_SCHEMA, encode_example, toy_example
from verbex_train.export import Exporter, validate_against_engine
from verbex_train.hashing import fnv1a32
from verbex_train.model import Config, VerbexModel
from verbex_train.patching import patch_starts
from verbex_train.train import loss_fn

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_patching_vectors():
    v = json.loads((ROOT / "tests" / "vectors" / "patching.json").read_text(encoding="utf-8"))
    for case in v["cases"]:
        assert patch_starts(bytes.fromhex(case["bytes_hex"]), v["p_max"]) == case["starts"], case["name"]


def test_patching_matches_engine_on_random_bytes():
    from verbex import _verbex

    rng = random.Random(0)
    for _ in range(200):
        b = bytes(rng.randrange(256) for _ in range(rng.randrange(0, 300)))
        assert patch_starts(b) == _verbex.patch_starts(b, 8)


def test_fnv_known_vectors():
    assert fnv1a32(b"") == 0x811C9DC5
    assert fnv1a32(b"a") == 0xE40C292C
    assert fnv1a32(b"foobar") == 0xBF9CF968


def test_align():
    t = "Total: 10. Subtotal: 10. Tax: 2."
    assert align(t, "Tax") == (25, 28)
    assert align(t, "10") is None  # ambiguous
    assert align(t, "10", evidence="Subtotal: 10") == (21, 23)
    assert align(t, "missing") is None
    assert align("café 5", "5") == (6, 7)  # byte offsets, not char offsets


def test_export_matches_engine_spec_and_loads():
    from verbex import Extractor

    c = Config.tiny()
    m = VerbexModel(c)
    rng = random.Random(1)
    m.train()
    for _ in range(3):  # populate observers
        loss_fn(m, encode_example(toy_example(rng), c), "cpu").backward()
    m.eval()
    with torch.no_grad():
        w = Exporter(m).run()
    validate_against_engine(w)
    ex = Extractor(w.to_bytes())
    r = ex.extract("Name: Ana Ito. Owes $12.50.", TOY_SCHEMA)
    assert set(r.data) == {"name", "city", "amount", "status"}
    for p in r.provenance:
        assert "Name: Ana Ito. Owes $12.50.".encode()[p.start : p.end].decode() == p.text


def test_margins_roundtrip_and_effect():
    from verbex import Extractor, _verbex

    from verbex_train.calibrate import choose_margins, set_margins

    model = _verbex.random_model_bytes(3)
    text = "Name: Ana Ito. Owes $12.50. Status: paid."
    huge = set_margins(model, [10**9] * 6)
    r = Extractor(huge).extract(text, TOY_SCHEMA)
    assert all(v is None for v in r.data.values())  # abstains everywhere
    assert Extractor(huge).model_hash != Extractor(model).model_hash
    # Threshold selection: leads 9,8 correct, 7 wrong -> margin 7 at precision 1.0.
    rows = [(0, 9, True), (0, 8, True), (0, 7, False)] * 10
    m, rep = choose_margins(rows, precision=1.0)
    assert m[0] == 7 and rep["string"]["precision"] == 1.0


def test_synth_labels_are_engine_valid():
    """Every synthetic span label decodes cleanly and normalizes to a non-null
    value under the engine's own rules (so training never teaches a value the
    engine would reject)."""
    import json as _json

    from verbex import _verbex

    from verbex_train.synth import DOMAINS, dataset

    recs = dataset(300, 5, list(DOMAINS) + ["random"])
    for rec in recs:
        sj = _json.dumps(rec["schema"])
        plan = _json.loads(_verbex.compile_plan(sj))
        kinds = {l["path"]: l for l in plan["leaves"]}
        tb = rec["text"].encode("utf-8")
        assert set(rec["labels"]) == set(kinds), (set(rec["labels"]) ^ set(kinds))
        for path, lab in rec["labels"].items():
            if lab is None:
                continue
            if "span" in lab:
                s, e = lab["span"]
                raw = tb[s:e].decode("utf-8")
                assert raw == raw.strip() and raw
                assert _verbex.normalize_leaf(sj, path, raw) is not None, (path, raw, kinds[path]["kind"])
            else:
                assert lab["choice"] in [c["value"] for c in kinds[path]["candidates"]], (path, lab)


def test_teacher_alignment_with_fake_client():
    """The teacher path end to end with a canned Claude response (no API call)."""
    import json as _json
    from types import SimpleNamespace

    from verbex_train.data import encode_example
    from verbex_train.model import Config
    from verbex_train.teacher import label_record

    text = "Invoice 7 from ACME Corp. Subtotal: $10.00. Total: $12.50. Status: paid. Total due on receipt."
    schema = {"type": "object", "properties": {
        "vendor": {"type": "string"}, "total": {"type": "number"}, "tax": {"type": "number"},
        "status": {"enum": ["paid", "unpaid"]}, "po": {"type": "string"}}}
    answer = {"fields": [
        {"path": "vendor", "quote": "ACME Corp", "evidence": None, "choice": None},
        {"path": "total", "quote": "$12.50", "evidence": "Total: $12.50", "choice": None},
        {"path": "tax", "quote": "$2.50", "evidence": None, "choice": None},      # not in text -> ignore
        {"path": "status", "quote": "paid", "evidence": None, "choice": 0},
        {"path": "po", "quote": None, "evidence": None, "choice": None},          # absent -> null
    ]}

    class FakeMessages:
        def create(self, **kw):
            assert kw["output_config"]["format"]["type"] == "json_schema"
            return SimpleNamespace(stop_reason="end_turn",
                                   content=[SimpleNamespace(type="text", text=_json.dumps(answer))])

    client = SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages()))
    rec, stats = label_record(client, {"text": text, "schema": schema})
    tb = text.encode()
    assert tb[slice(*rec["labels"]["vendor"]["span"])] == b"ACME Corp"
    assert tb[slice(*rec["labels"]["total"]["span"])] == b"$12.50"
    assert rec["labels"]["tax"] == {"ignore": True}
    assert rec["labels"]["status"] == {"choice": "paid"}
    assert rec["labels"]["po"] is None
    assert stats == {"span": 2, "choice": 1, "null": 1, "ignored": 1}
    e = encode_example(rec, Config.tiny())  # ignored leaf excluded from the loss
    assert len(e.span_leaves) + len(e.choice_leaves) == 4
