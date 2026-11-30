"""Prints a markdown comparison of evaluation reports written by `train --synth`.

    python scripts/compare_runs.py E2=../target/synth_small_v2.vbx.eval.json E3=../target/synth_small_e3.vbx.eval.json
"""

import json
import sys

KINDS = ["date", "integer", "number", "string", "enum", "boolean"]


def row(name, split, rep):
    o = rep["overall"]
    k = rep["by_kind"]
    f1 = " / ".join(f"{k[x]['f1']:.2f}" if x in k else "-" for x in KINDS)
    return (f"| {name} | {split} | {o['precision']:.2f} | {o['recall']:.2f} | **{o['f1']:.2f}** | "
            f"{100 * o['fabrication_rate']:.1f}% | {f1} |")


def main():
    print("| Run | Split | P | R | F1 | Fabrication | F1 by kind (" + " / ".join(KINDS) + ") |")
    print("|---|---|---|---|---|---|---|")
    for arg in sys.argv[1:]:
        name, path = arg.split("=", 1)
        rep = json.load(open(path))
        for split, r in rep.items():
            print(row(name, split, r))


if __name__ == "__main__":
    main()
