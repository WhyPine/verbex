"""Uniform weight averaging ("model soup") of float checkpoints that share a pretrained init.

    python scripts/average_models.py a.vbx.pt b.vbx.pt c.vbx.pt --out ../target/soup.vbx \
        --eval-data mwoz=../data/real/mwoz_test.jsonl

Averages the float state dicts written by train.py (`<out>.pt`), exports the
result to `.vbx`, checks float/integer agreement, and writes `<out>.eval.json`
on the seed-0 evaluation sets that train.py uses, so `compare_runs.py` applies.
"""

from __future__ import annotations

import argparse
import json

import torch

from verbex_train.export import export
from verbex_train.model import Config, VerbexModel
from verbex_train.synth import HELDOUT_DOMAINS, TRAIN_DOMAINS, dataset
from verbex_train.train import agreement


def average(paths: list[str]) -> dict:
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    if any(ck["config"] != cks[0]["config"] for ck in cks):
        raise SystemExit("checkpoints have different configs")
    state = {}
    for k, v in cks[0]["state"].items():
        if v.is_floating_point():
            state[k] = sum(ck["state"][k] for ck in cks) / len(cks)
        else:
            if any(not torch.equal(ck["state"][k], v) for ck in cks):
                raise SystemExit(f"non-float tensor {k} differs between checkpoints")
            state[k] = v
    return {"config": cks[0]["config"], "state": state, "qat": cks[0]["qat"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="float checkpoints (<run>.vbx.pt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0, help="evaluation-set seed, as in train.py")
    ap.add_argument("--eval-data", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--min-agreement", type=float, default=0.95)
    args = ap.parse_args(argv)

    soup = average(args.models)
    c = Config(**soup["config"])
    model = VerbexModel(c)
    model.load_state_dict(soup["state"])
    model.set_qat(soup["qat"])
    model.eval()
    torch.save(soup, args.out + ".pt")
    data = export(model, args.out, meta={"soup_of": args.models})
    print(f"exported {args.out} ({len(data) / 1e6:.2f} MB) from {len(args.models)} checkpoints")

    from verbex_train.evaluate import evaluate

    held = dataset(args.eval, 10_000 + args.seed, TRAIN_DOMAINS)
    rate, n = agreement(model, data, held, c, "cpu")
    print(f"float-vs-integer decision agreement: {rate:.3f} over {n} fields")
    report = {"in_domain": evaluate(data, held),
              "heldout_domain_job": evaluate(data, dataset(args.eval, 20_000 + args.seed, HELDOUT_DOMAINS))}
    for spec in args.eval_data:
        name, path = spec.split("=", 1)
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()][: args.eval]
        report[name] = evaluate(data, recs, check_threads=0)
    with open(args.out + ".eval.json", "w") as f:
        json.dump(report, f, indent=1)
    if rate < args.min_agreement:
        raise SystemExit(f"export check failed: agreement {rate:.3f} < {args.min_agreement}")


if __name__ == "__main__":
    main()
