"""Score GLiNER2 and a Verbex model on the same documents with the same rules.

    python scripts/baseline_gliner2.py ../target/e10_enumaug_pre.vbx \
        --eval-data mwoz=../data/real/mwoz_test.jsonl --out ../target/baseline_gliner2.json

Both systems are scored on the same flat (top-level) leaves of the seed-0
evaluation sets train.py uses. GLiNER2's text answers go through Verbex's own
leaf normalization, the same one applied to the gold spans, so "$1,200" and
"1200" match for both. Nested and array leaves are skipped, since GLiNER2's
structures are flat; the held-out job set and MultiWOZ have none.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from decimal import Decimal

from verbex_train.evaluate import _same
from verbex_train.synth import HELDOUT_DOMAINS, TRAIN_DOMAINS, dataset


def gold_value(sj, path, lab, tb, vx):
    if lab is None:
        return None
    if "choice" in lab:
        return lab["choice"]
    s, e = lab["span"]
    norm = vx.normalize_leaf(sj, path, tb[s:e].decode("utf-8"))
    return None if norm is None else json.loads(norm, parse_float=Decimal)


def gold_values(sj, path, lab, tb, vx):
    """Every acceptable value: the span, plus any `alts` spans (e.g. each labelled party mention)."""
    if lab is None or "choice" in lab:
        return [gold_value(sj, path, lab, tb, vx)]
    out = []
    for s, e in [lab["span"]] + lab.get("alts", []):
        v = gold_value(sj, path, {"span": [s, e]}, tb, vx)
        if v is not None:
            out.append(v)
    return out or [None]


def _canon(v):
    """Strings compare with whitespace collapsed, case folded and edge punctuation dropped."""
    return " ".join(v.split()).strip(" .,;:'\"").casefold() if isinstance(v, str) else v


def matches(got, wants) -> bool:
    return any(w is not None and _same(_canon(got), _canon(w)) for w in wants)


def score(records, predict, vx):
    """predict(rec, leaves) -> {path: value or None}. Returns the evaluate.py report shape."""
    c = defaultdict(lambda: defaultdict(int))
    cf = defaultdict(lambda: defaultdict(int))
    t0 = time.perf_counter()
    for rec in records:
        sj = json.dumps(rec["schema"])
        leaves = [l for l in json.loads(vx.compile_plan(sj))["leaves"] if "." not in l["path"] and "[" not in l["path"]]
        got_all = predict(rec, leaves)
        tb = rec["text"].encode("utf-8")
        for l in leaves:
            path = l["path"]
            lab = rec["labels"].get(path)
            if path not in rec["labels"] or (isinstance(lab, dict) and lab.get("ignore")):
                continue
            wants = gold_values(sj, path, lab, tb, vx)
            got = got_all.get(path)
            for k in (c[l["kind"]], cf[path]):
                if wants == [None]:
                    k["gold_null"] += 1
                    k["fabricated"] += got is not None
                else:
                    k["gold"] += 1
                if got is not None:
                    k["emitted"] += 1
                    k["correct"] += matches(got, wants)
    secs = time.perf_counter() - t0

    def summarize(k):
        p = k["correct"] / k["emitted"] if k["emitted"] else 1.0
        r = k["correct"] / k["gold"] if k["gold"] else 1.0
        return {"precision": round(p, 4), "recall": round(r, 4),
                "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
                "fabrication_rate": round(k["fabricated"] / k["gold_null"], 4) if k["gold_null"] else 0.0,
                "gold": k["gold"], "gold_null": k["gold_null"]}

    total = defaultdict(int)
    for k in c.values():
        for key, v in k.items():
            total[key] += v
    return {"overall": summarize(total), "by_kind": {kind: summarize(k) for kind, k in sorted(c.items())},
            "by_field": {f: summarize(k) for f, k in sorted(cf.items())},
            "documents": len(records), "ms_per_doc": round(1000 * secs / max(1, len(records)), 1)}


def gliner_predictor(model, vx, threshold):
    def predict(rec, leaves):
        props = rec["schema"].get("properties", {})
        fields = []
        for l in leaves:
            s = props.get(l["path"], {})
            spec = {"name": l["path"], "dtype": "str", "description": s.get("description") or l["path"].replace("_", " ")}
            if l["kind"] == "enum":
                spec["choices"] = [str(o) for o in s["enum"]]
            elif l["kind"] == "boolean":
                spec["choices"] = ["true", "false"]
            fields.append(spec)
        res = model.extract_json(rec["text"], {"record": fields}, threshold=threshold)
        rows = res.get("record") or [{}]
        row = rows[0] if isinstance(rows, list) and rows else (rows if isinstance(rows, dict) else {})
        sj = json.dumps(rec["schema"])
        out = {}
        for l in leaves:
            v = row.get(l["path"])
            if isinstance(v, list):
                v = v[0] if v else None
            if isinstance(v, dict):
                v = v.get("text")
            if v is None or v == "":
                out[l["path"]] = None
            elif l["kind"] == "enum":
                opts = {str(o): o for o in props[l["path"]]["enum"]}
                out[l["path"]] = opts.get(str(v))
            elif l["kind"] == "boolean":
                out[l["path"]] = {"true": True, "false": False}.get(str(v).lower())
            else:
                norm = vx.normalize_leaf(sj, l["path"], str(v))
                out[l["path"]] = None if norm is None else json.loads(norm, parse_float=Decimal)
        return out
    return predict


def verbex_predictor(ex):
    from verbex_train.evaluate import get_path

    def predict(rec, leaves):
        data = ex.extract(rec["text"], rec["schema"]).data
        return {l["path"]: get_path(data, l["path"]) for l in leaves}
    return predict


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("verbex_model")
    ap.add_argument("--gliner", default="fastino/gliner2-base-v1")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threshold", type=float, action="append", help="GLiNER2 thresholds (default 0.5)")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--eval-data", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--no-synth", action="store_true", help="skip the synthetic in-domain and job sets")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import torch
    import verbex
    from gliner2 import GLiNER2
    from verbex import _verbex as vx

    torch.set_num_threads(16)
    sets = {} if args.no_synth else {"in_domain_flat": dataset(args.n, 10_000, TRAIN_DOMAINS),
                                     "heldout_domain_job": dataset(args.n, 20_000, HELDOUT_DOMAINS)}
    for spec in args.eval_data:
        name, path = spec.split("=", 1)
        sets[name] = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()][: args.n]

    ex = verbex.Extractor(open(args.verbex_model, "rb").read())
    model = GLiNER2.from_pretrained(args.gliner)
    model.to(args.device)
    model.eval()
    report = {}
    for name, recs in sets.items():
        report.setdefault("verbex", {})[name] = score(recs, verbex_predictor(ex), vx)
        print("verbex", name, report["verbex"][name]["overall"], report["verbex"][name]["ms_per_doc"], "ms/doc", flush=True)
        for th in args.threshold or [0.5]:
            key = f"gliner2@{th}"
            with torch.inference_mode():
                report.setdefault(key, {})[name] = score(recs, gliner_predictor(model, vx, th), vx)
            print(key, name, report[key][name]["overall"], report[key][name]["ms_per_doc"], "ms/doc", flush=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
