"""Calibrate synth-trained models on invented schemas and re-evaluate (DESIGN.md §11).

Margins are fitted only on documents over randomly invented schemas (seed 30000),
never on the held-out `job` domain; evaluation uses the same in-domain (seed 10000)
and job (seed 20000) sets as train.py --synth --eval 400.

    python scripts/calibrate_runs.py ../target/e5_pre.vbx ../target/e4g_scratch.vbx --precision 0.95 0.98 --scales 0.1 0.25 0.5
"""

from __future__ import annotations

import argparse
import json

from verbex_train.calibrate import choose_margins, collect, set_margins
from verbex_train.evaluate import evaluate
from verbex_train.synth import TRAIN_DOMAINS, dataset


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--precision", type=float, nargs="+", default=[0.95])
    ap.add_argument("--cal", type=int, default=600, help="invented-schema calibration documents")
    ap.add_argument("--eval", type=int, default=400)
    ap.add_argument("--scales", type=float, nargs="*", default=[],
                    help="also evaluate the first target's margins multiplied by each scale (the precision/recall dial)")
    args = ap.parse_args(argv)

    cal = dataset(args.cal, 30_000, ["random"])
    sets = {"in_domain": dataset(args.eval, 10_000, TRAIN_DOMAINS), "job": dataset(args.eval, 20_000, ["job"])}
    print("| Model | Precision target | In-domain F1 | In-domain fabrication | Job P | Job R | Job F1 | Job fabrication | Margins |")
    print("|---|---|---|---|---|---|---|---|---|")
    for path in args.models:
        m = open(path, "rb").read()
        rows = collect(m, cal)
        first, _ = choose_margins(rows, args.precision[0])
        runs = [("none", None)] + [(str(p), choose_margins(rows, p)[0]) for p in args.precision]
        runs += [(f"{args.precision[0]} x{s}", [round(x * s) for x in first]) for s in args.scales]
        for label, margins in runs:
            mc = set_margins(m, margins) if margins else m
            if margins and " x" not in label:
                with open(path.removesuffix(".vbx") + f".cal{round(float(label) * 100)}.vbx", "wb") as f:
                    f.write(mc)
            o = {k: evaluate(mc, d, check_threads=0)["overall"] for k, d in sets.items()}
            i, j = o["in_domain"], o["job"]
            print(f"| {path.rsplit('/', 1)[-1]} | {label} | {i['f1']:.2f} | {i['fabrication_rate']:.1%} | "
                  f"{j['precision']:.2f} | {j['recall']:.2f} | **{j['f1']:.2f}** | **{j['fabrication_rate']:.1%}** | "
                  f"{json.dumps(margins) if margins else '0'} |", flush=True)


if __name__ == "__main__":
    main()
