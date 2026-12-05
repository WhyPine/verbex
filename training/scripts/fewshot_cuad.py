"""Few-shot fine-tuning race on CUAD contracts: Verbex against GLiNER2.

    python scripts/fewshot_cuad.py --sizes 50 200 388 --out ../target/fewshot_cuad.json

For each training size N, both systems are fine-tuned on the same first N
training contracts (a fixed shuffle of cuad_train.jsonl, two records per
contract) and scored on all of cuad_test.jsonl with baseline_gliner2.score.

* Verbex starts from E10 (`--verbex-init`) and is fine-tuned with train.py.
  Synthetic replay keeps 1 - --data-frac of each batch so the general skill
  is not forgotten. The engine scored is the exported integer model.
* GLiNER2 starts from gliner2-base-v1 and is fine-tuned with its own trainer
  at the library's default settings (10 epochs, encoder lr 1e-5, task lr 5e-4).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys

sys.path.insert(0, os.path.dirname(__file__))
from baseline_gliner2 import gliner_predictor, score, verbex_predictor  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def subset(train, n, seed=0):
    contracts = [train[i:i + 2] for i in range(0, len(train), 2)]
    random.Random(seed).shuffle(contracts)
    return [r for c in contracts[:n] for r in c]


def to_gliner(rec):
    from gliner2.training.data import InputExample, Structure

    tb = rec["text"].encode("utf-8")
    props = rec["schema"]["properties"]
    fields, desc = {}, {}
    for k, lab in rec["labels"].items():
        if isinstance(lab, dict) and lab.get("ignore"):
            continue
        fields[k] = None if lab is None else tb[lab["span"][0]:lab["span"][1]].decode("utf-8")
        desc[k] = props[k].get("description", k)
    return InputExample(text=rec["text"], structures=[Structure("record", desc, **fields)])


def train_verbex(recs_path, n, args):
    out = os.path.join(args.workdir, f"fs_verbex_{n}.vbx")
    cmd = [sys.executable, "-W", "ignore", "-u", "-m", "verbex_train.train", "--synth", "--random-frac", "0.5",
           "--config", "medium", "--init", args.verbex_init, "--data", recs_path, "--data-frac", str(args.data_frac),
           "--steps", str(args.verbex_steps), "--lr", str(args.verbex_lr), "--qat-from", "0", "--eval", "200",
           "--seed", "0", "--out", out] + args.verbex_extra
    with open(out + ".log", "w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=os.path.join(ROOT, "training"))
    return out


def train_gliner(examples, n, args):
    from gliner2 import GLiNER2
    from gliner2.training.config import TrainingConfig
    from gliner2.training.trainer import ExtractorTrainer

    model = GLiNER2.from_pretrained("fastino/gliner2-base-v1")
    cfg = TrainingConfig(output_dir=os.path.join(args.workdir, f"fs_gliner_{n}"), num_epochs=args.gliner_epochs,
                         eval_strategy="no", save_best=False, num_workers=0, logging_steps=50, seed=0,
                         fp16=False, bf16=True)
    ExtractorTrainer(model, cfg).train(train_data=examples)
    model.eval()
    return model


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="../data/cuad/cuad_train.jsonl")
    ap.add_argument("--test", default="../data/cuad/cuad_test.jsonl")
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 200, 388])
    ap.add_argument("--systems", nargs="+", default=["verbex", "gliner2"])
    ap.add_argument("--verbex-init", default="../target/e10_enumaug_pre.vbx.pt")
    ap.add_argument("--verbex-steps", type=int, default=1500)
    ap.add_argument("--verbex-lr", type=float, default=5e-4)
    ap.add_argument("--data-frac", type=float, default=0.8)
    ap.add_argument("--verbex-extra", nargs="*", default=[], help="extra train.py flags, e.g. --span-inside")
    ap.add_argument("--gliner-epochs", type=int, default=10)
    ap.add_argument("--workdir", default="../target")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import torch
    import verbex
    from verbex import _verbex as vx

    os.makedirs(args.workdir, exist_ok=True)
    train = [json.loads(l) for l in open(args.train, encoding="utf-8") if l.strip()]
    test = [json.loads(l) for l in open(args.test, encoding="utf-8") if l.strip()]
    report = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for n in args.sizes:
        recs = subset(train, n)
        path = os.path.join(args.workdir, f"cuad_train_{n}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        if "verbex" in args.systems:
            vbx = train_verbex(os.path.abspath(path), n, args)
            ex = verbex.Extractor(open(vbx, "rb").read())
            report[f"verbex@{n}"] = score(test, verbex_predictor(ex), vx)
            print(f"verbex@{n}", report[f"verbex@{n}"]["overall"], flush=True)
        if "gliner2" in args.systems:
            model = train_gliner([to_gliner(r) for r in recs], n, args)
            model.to("cpu")
            with torch.inference_mode():
                report[f"gliner2@{n}"] = score(test, gliner_predictor(model, vx, 0.5), vx)
            print(f"gliner2@{n}", report[f"gliner2@{n}"]["overall"], flush=True)
            del model
            torch.cuda.empty_cache()
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
