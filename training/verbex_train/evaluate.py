"""Evaluation harness for the metrics in DESIGN.md §9, run on the integer engine.

Per leaf kind:
  precision  = correct emitted values / emitted values
  recall     = correct emitted values / gold non-null values
  F1
  fabrication rate = non-null outputs on gold-null leaves / gold-null leaves
Global:
  ungrounded rate  = emitted span values whose provenance is not the exact
                     source bytes (0 by construction; measured anyway)
  thread invariance = identical output_hash with 1 thread vs all threads

"Correct" compares the engine's output to the label after the engine's own
normalization (so "$1,234.50" == "1234.50" for a number).

    python -m verbex_train.evaluate --model m.vbx --data test.jsonl
    python -m verbex_train.evaluate --model m.vbx --synth job --n 500
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from decimal import Decimal

_TOKEN = re.compile(r"([^.\[\]]+)|\[(\d+)\]")


def get_path(data, path: str):
    cur = data
    for key, idx in _TOKEN.findall(path):
        if cur is None:
            return None
        if key:
            cur = cur.get(key) if isinstance(cur, dict) else None
        else:
            i = int(idx)
            cur = cur[i] if isinstance(cur, list) and i < len(cur) else None
    return cur


def _same(a, b) -> bool:
    if isinstance(a, (Decimal, int, float)) and not isinstance(a, bool) and isinstance(b, (Decimal, int, float)) and not isinstance(b, bool):
        return Decimal(str(a)) == Decimal(str(b))
    return a == b


def evaluate(model_bytes: bytes, records: list[dict], check_threads: int = 50) -> dict:
    import verbex
    from verbex import _verbex

    ex = verbex.Extractor(model_bytes)
    c = defaultdict(lambda: defaultdict(int))
    ungrounded = emitted_spans = 0
    for rec in records:
        sj = json.dumps(rec["schema"])
        out = ex.extract(rec["text"], rec["schema"])
        plan = {l["path"]: l for l in json.loads(_verbex.compile_plan(sj))["leaves"]}
        tb = rec["text"].encode("utf-8")
        for p in out.provenance:
            emitted_spans += 1
            if tb[p.start : p.end].decode("utf-8", "replace") != p.text:
                ungrounded += 1
        for path, lab in rec["labels"].items():
            if isinstance(lab, dict) and lab.get("ignore"):
                continue
            kind = plan[path]["kind"]
            got = get_path(out.data, path)
            if lab is None:
                want = None
            elif "choice" in lab:
                want = lab["choice"]
            else:
                s, e = lab["span"]
                norm = _verbex.normalize_leaf(sj, path, tb[s:e].decode("utf-8"))
                want = None if norm is None else json.loads(norm, parse_float=Decimal)
            k = c[kind]
            if want is None:
                k["gold_null"] += 1
                if got is not None:
                    k["fabricated"] += 1
            else:
                k["gold"] += 1
            if got is not None:
                k["emitted"] += 1
                if want is not None and _same(got, want):
                    k["correct"] += 1

    def summarize(k):
        p = k["correct"] / k["emitted"] if k["emitted"] else 1.0
        r = k["correct"] / k["gold"] if k["gold"] else 1.0
        return {
            "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "fabrication_rate": round(k["fabricated"] / k["gold_null"], 4) if k["gold_null"] else 0.0,
            "gold": k["gold"], "gold_null": k["gold_null"],
        }

    total = defaultdict(int)
    for k in c.values():
        for key, v in k.items():
            total[key] += v
    report = {"overall": summarize(total), "by_kind": {kind: summarize(k) for kind, k in sorted(c.items())},
              "ungrounded_rate": ungrounded / emitted_spans if emitted_spans else 0.0,
              "documents": len(records)}

    # Thread invariance (the engine reads VERBEX_THREADS on every call).
    if check_threads:
        sample = records[:check_threads]
        base = [ex.extract(r["text"], r["schema"]).output_hash for r in sample]
        old = os.environ.get("VERBEX_THREADS")
        os.environ["VERBEX_THREADS"] = "1"
        try:
            single = [ex.extract(r["text"], r["schema"]).output_hash for r in sample]
        finally:
            if old is None:
                os.environ.pop("VERBEX_THREADS", None)
            else:
                os.environ["VERBEX_THREADS"] = old
        report["thread_invariant"] = base == single
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data")
    ap.add_argument("--synth", help="comma-separated synthetic domains, e.g. 'job' or 'invoice,contact'")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args(argv)
    if args.synth:
        from .synth import dataset

        records = dataset(args.n, args.seed, args.synth.split(","))
    else:
        records = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    print(json.dumps(evaluate(open(args.model, "rb").read(), records), indent=1))


if __name__ == "__main__":
    main()
