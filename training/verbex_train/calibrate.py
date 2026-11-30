"""Abstention calibration (DESIGN.md §4.4, §8.5).

For each leaf kind, picks the smallest integer margin m such that, on held-out
data, the leaves the *integer engine* would emit (lead > m) reach the target
precision. "Correct" means the value the engine would emit equals the label's value
after the engine's own normalization (so "$12.50" and "12.50" agree for a
number); emitting anything for a leaf labelled null is an error.
The margins are then written into the `.vbx` file.

    python -m verbex_train.calibrate --model toy.vbx --data heldout.jsonl --precision 0.99 --out toy.cal.vbx
    python -m verbex_train.calibrate --model toy.vbx --toy 500 --out toy.cal.vbx
"""

from __future__ import annotations

import argparse
import json
import random
import struct

import numpy as np

KINDS = ["string", "number", "integer", "date", "boolean", "enum"]


def collect(model_bytes: bytes, records: list[dict]) -> list[tuple[int, int, bool]]:
    """Returns (margin_index, lead, correct) for every leaf with a candidate."""
    from verbex import _verbex

    ex = _verbex.Extractor.from_bytes(model_bytes)
    rows = []
    for rec in records:
        schema_json = json.dumps(rec["schema"])
        scores = json.loads(ex.leaf_scores_json(rec["text"], schema_json))
        plan = json.loads(_verbex.compile_plan(schema_json))
        cands = {l["path"]: [c["value"] for c in l["candidates"]] for l in plan["leaves"]}
        tb = rec["text"].encode("utf-8")
        for leaf in scores["leaves"]:
            if leaf["lead"] is None or leaf["value"] is None:
                # No candidate, or the engine's own guards (token cut, unparseable)
                # null it regardless of margin: never emitted, so it cannot
                # affect precision.
                continue
            lab = rec.get("labels", {}).get(leaf["path"])
            if isinstance(lab, dict) and lab.get("ignore"):
                continue
            cand = leaf["candidate"]
            if lab is None:
                ok = False
            elif "span" in cand:
                if "span" not in lab or leaf["value"] is None:
                    ok = False
                else:
                    s, e = lab["span"]
                    want = _verbex.normalize_leaf(schema_json, leaf["path"], tb[s:e].decode("utf-8"))
                    ok = want is not None and want == leaf["value"]
            else:
                vals = cands[leaf["path"]]
                ok = "choice" in lab and vals[cand["choice"]] == lab["choice"]
            rows.append((leaf["margin_index"], leaf["lead"], ok))
    return rows


def choose_margins(rows, precision: float, min_support: int = 20) -> tuple[list[int], dict]:
    margins, report = [0] * 6, {}
    for k, name in enumerate(KINDS):
        pts = sorted(((lead, ok) for mi, lead, ok in rows if mi == k), reverse=True)
        if len(pts) < min_support:
            report[name] = {"margin": 0, "note": f"only {len(pts)} samples; left at 0"}
            continue
        # Sweep thresholds from high to low; keep the lowest one meeting precision.
        best_m, tp = None, 0
        for i, (lead, ok) in enumerate(pts):
            tp += ok
            # Emitting all leads >= this one == margin just below it.
            if (i + 1 == len(pts) or pts[i + 1][0] < lead) and tp / (i + 1) >= precision:
                best_m = lead - 1
        if best_m is None:
            best_m = pts[0][0]  # nothing reaches the target: abstain always
        emitted = [(l, ok) for l, ok in pts if l > best_m]
        prec = sum(ok for _, ok in emitted) / max(len(emitted), 1)
        margins[k] = int(best_m)
        report[name] = {"margin": int(best_m), "emitted": len(emitted), "of": len(pts), "precision": round(prec, 4)}
    return margins, report


def set_margins(model_bytes: bytes, margins: list[int]) -> bytes:
    """Returns a copy of the .vbx with the `margins` tensor replaced."""
    assert model_bytes[:4] == b"VBX\x01"
    (hlen,) = struct.unpack("<I", model_bytes[4:8])
    header = json.loads(model_bytes[8 : 8 + hlen])
    t = next(t for t in header["tensors"] if t["name"] == "margins")
    blob = bytearray(model_bytes[8 + hlen :])
    blob[t["offset"] : t["offset"] + 24] = np.asarray(margins, dtype="<i4").tobytes()
    header.setdefault("meta", {})["calibrated"] = True
    h = json.dumps(header).encode()
    return model_bytes[:4] + struct.pack("<I", len(h)) + h + bytes(blob)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", help="held-out JSONL with labels")
    ap.add_argument("--toy", type=int, help="use N synthetic toy examples instead")
    ap.add_argument("--precision", type=float, default=0.99)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    model = open(args.model, "rb").read()
    if args.toy:
        from .data import toy_example

        rng = random.Random(20_000)
        records = [toy_example(rng) for _ in range(args.toy)]
    else:
        records = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    margins, report = choose_margins(collect(model, records), args.precision)
    out = set_margins(model, margins)
    open(args.out, "wb").write(out)
    print(json.dumps(report, indent=1))
    print(f"wrote {args.out} with margins {margins}")


if __name__ == "__main__":
    main()
