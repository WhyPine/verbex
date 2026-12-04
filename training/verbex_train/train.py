"""Training loop (single document per forward; leaves batched).

    python -m verbex_train.train --toy --config tiny --steps 1500 --out toy.vbx

`--toy` trains on synthetic customer notes, a pipeline smoke test that the
float model learns, exports to integer, and the Rust engine reproduces it.
Real training passes `--data train.jsonl` (see data.py for the record format).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from decimal import Decimal, InvalidOperation

import torch
import torch.nn.functional as F

from .data import TOY_SCHEMA, Encoded, encode_batch, encode_example, toy_example
from .export import export
from .model import Config, VerbexModel


def forward_logits(model: VerbexModel, e: Encoded, dev):
    bytes_, patches = model.encode_doc(e.ids.to(dev), e.ngrams.to(dev), e.patch_idx.to(dev), e.n_patches)
    f = model.encode_fields(e.q_ids.to(dev), e.q_ngrams.to(dev), e.q_mask.to(dev), patches)
    null = model.null_logit(f)
    out = {"null": null, "null_c": model.null_choice_logit(f), "span": None, "choice": None}
    if e.span_leaves:
        idx = torch.tensor(e.span_leaves, device=dev)
        out["span"] = (idx, *model.span_scores(f[idx], bytes_))
    if e.choice_leaves:
        ci, cn, cm = encode_batch(e.cand_texts, model.c)
        cands = model.encode_candidates(ci.to(dev), cn.to(dev), cm.to(dev))
        out["choice"] = [model.choice_scores(f[i : i + 1], cands[torch.tensor(cids, device=dev)][None], bytes_)[0]
                         for i, cids in zip(e.choice_leaves, e.choice_cands)]
    return out


def loss_fn(model: VerbexModel, e: Encoded, dev, parts: dict | None = None) -> torch.Tensor:
    o = forward_logits(model, e, dev)
    null, losses = o["null"], []
    if o["span"] is not None:
        idx, st, en = o["span"]
        n = null[idx]
        # Joint normalizer over {null} U {(s, e)} with the factorized score start_s + end_e.
        lz = torch.logsumexp(torch.stack([n, torch.logsumexp(st, -1) + torch.logsumexp(en, -1)], -1), -1)
        tgt = torch.stack([n[j] if t is None else torch.logsumexp(torch.stack([st[j, a] + en[j, b] for a, b in t]), 0)
                           for j, t in enumerate(e.span_targets)])
        losses.append(lz - tgt)
        if parts is not None:
            parts.setdefault("span", []).append(float((lz - tgt).mean()))
    if o["choice"] is not None:
        for i, scores, t in zip(e.choice_leaves, o["choice"], e.choice_targets):
            logits = torch.cat([o["null_c"][i : i + 1], scores])
            ce = F.cross_entropy(logits[None], torch.tensor([t], device=dev))
            losses.append(ce[None])
            if parts is not None:
                parts.setdefault("choice", []).append(float(ce))
    if not losses:  # every leaf is an ignore label
        return null.sum() * 0.0
    return torch.cat(losses).mean()


def word_edges(text: bytes) -> tuple[list[bool], list[bool]]:
    """Mirror of the engine's word-edge rule: no span edge inside a run of ASCII letters or digits."""
    cls = [1 if chr(b).isascii() and chr(b).isalpha() else 2 if 48 <= b <= 57 else 0 for b in text]
    joined = [cls[i] != 0 and cls[i] == cls[i + 1] for i in range(len(text) - 1)]
    can_start = [i == 0 or not joined[i - 1] for i in range(len(text))]
    can_end = [i + 1 == len(text) or not joined[i] for i in range(len(text))]
    return can_start, can_end


@torch.no_grad()
def float_predict(model: VerbexModel, e: Encoded, dev) -> list:
    """Float-model decode with the engine's rules (for float-vs-integer comparison)."""
    o = forward_logits(model, e, dev)
    preds: list = [None] * len(e.leaves)
    if o["span"] is not None:
        idx, st, en = o["span"]
        L = model.c.max_span
        T = st.shape[1]
        s_idx = torch.arange(T, device=dev)
        valid = (s_idx[None, :] <= s_idx[:, None]) & (s_idx[:, None] - s_idx[None, :] < L)  # [e, s]
        can_start, can_end = word_edges(bytes(e.ids.tolist()))
        valid &= torch.tensor(can_end, device=dev)[:, None] & torch.tensor(can_start, device=dev)[None, :]
        for j, leaf in enumerate(idx.tolist()):
            sc = (en[j][:, None] + st[j][None, :]).masked_fill(~valid, float("-inf"))
            best = int(sc.argmax())
            ee, ss = divmod(best, T)
            if sc.flatten()[best] > o["null"][leaf]:
                preds[leaf] = ("span", ss, ee + 1)
    if o["choice"] is not None:
        for i, scores in zip(e.choice_leaves, o["choice"]):
            k = int(scores.argmax())
            if scores[k] > o["null_c"][i]:
                preds[i] = ("choice", k)
    return preds


def agreement(model: VerbexModel, data: bytes, records: list[dict], c: Config, dev) -> tuple[float, int]:
    """Fraction of leaf decisions on which the float model and the exported integer engine agree."""
    import verbex

    agree = n = 0
    ex = verbex.Extractor(data)
    for rec in records:
        e = encode_example(rec, c)
        fp = float_predict(model, e, dev)
        out = ex.extract(rec["text"], rec["schema"])
        by_path = {p.path: (p.start, p.end) for p in out.provenance}
        for leaf, pred in zip(e.leaves, fp):
            n += 1
            got = out.data.get(leaf["path"])
            if pred is None:
                agree += got is None
            elif pred[0] == "span":
                agree += by_path.get(leaf["path"]) == (pred[1], pred[2])
            else:
                agree += got == leaf["candidates"][pred[1]]["value"]
    return agree / max(n, 1), n


def _num(s):
    try:
        return Decimal(str(s))
    except (InvalidOperation, TypeError):
        return None


def evaluate_engine(model_bytes: bytes, records: list[dict]) -> dict:
    """Field accuracy of the *integer engine* (what ships), plus fabrication rate."""
    import verbex

    ex = verbex.Extractor(model_bytes)
    correct = total = fabricated = absent = 0
    for rec in records:
        data = ex.extract(rec["text"], rec["schema"]).data
        tb = rec["text"].encode()
        for key, lab in rec["labels"].items():
            total += 1
            got = data.get(key)
            if lab is None:
                absent += 1
                fabricated += got is not None
                correct += got is None
            elif "choice" in lab:
                correct += got == lab["choice"]
            else:
                want = tb[lab["span"][0] : lab["span"][1]].decode()
                kind = rec["schema"]["properties"][key].get("type")
                correct += (_num(got) == _num(want)) if kind == "number" else (got == want)
    return {"field_acc": correct / max(total, 1), "fabrication_rate": fabricated / max(absent, 1), "fields": total}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="tiny", help="tiny | small | medium | base | path to JSON")
    ap.add_argument("--data", nargs="+", help="training JSONL file(s); with several, each file is drawn equally often")
    ap.add_argument("--data-frac", type=float, default=0.5,
                    help="with --synth and --data: probability that a training document comes from --data")
    ap.add_argument("--eval-data", action="append", default=[], metavar="NAME=PATH",
                    help="extra held-out JSONL to report (first --eval records), e.g. squad=../data/real/squad_dev.jsonl")
    ap.add_argument("--toy", action="store_true", help="train on synthetic toy data")
    ap.add_argument("--random-frac", type=float, default=0.0,
                    help="with --synth: fraction of training documents over randomly invented schemas")
    ap.add_argument("--synth", action="store_true",
                    help="train on the multi-domain generator (synth.py); evaluate in-domain and on the held-out 'job' domain")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--qat-from", type=float, default=0.6, help="fraction of steps before QAT starts")
    ap.add_argument("--out", default="model.vbx")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", help="pretrained checkpoint (pretrain.py) to start from")
    ap.add_argument("--eval", type=int, default=200)
    ap.add_argument("--min-agreement", type=float, default=0.95,
                    help="fail if the integer engine disagrees with the float model more often than this")
    ap.add_argument("--ckpt-every", type=int, default=500,
                    help="save <out>.ckpt every N steps (0 = never); rerun the same command with --resume to continue")
    ap.add_argument("--resume", action="store_true", help="continue from <out>.ckpt if it exists")
    ap.add_argument("--enum-aug", type=float, default=0.0,
                    help="with --synth and --data: per-property probability of perturbing a --data record's enum "
                         "options (shuffle, subset, distractors); see data.augment_enums")
    ap.add_argument("--ema", type=float, default=0.0,
                    help="keep an exponential moving average of the weights with this decay (e.g. 0.9995) "
                         "and export it instead of the final weights; 0 = off")
    ap.add_argument("--ema-from", type=float, default=None,
                    help="fraction of steps before the EMA starts (default: --qat-from)")
    ap.add_argument("--ema-recal", type=int, default=400,
                    help="documents used to re-observe activation ranges for the EMA weights")
    ap.add_argument("--enum-aug-synth", type=float, default=0.0,
                    help="with --synth: the same enum perturbation applied to synthetic documents")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    if args.config == "tiny":
        c = Config.tiny()
    elif args.config == "small":
        c = Config.small()
    elif args.config == "medium":
        c = Config.medium()
    elif args.config == "base":
        c = Config()
    else:
        c = Config(**json.load(open(args.config)))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = VerbexModel(c).to(dev)
    if args.init:
        ck = torch.load(args.init, map_location=dev, weights_only=False)
        own = model.state_dict()
        loaded = {k: v for k, v in ck["state"].items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(loaded, strict=False)
        print(f"initialized {len(loaded)}/{len(own)} tensors from {args.init}")

    real = [[json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] for p in (args.data or [])]
    if args.synth:
        from .synth import HELDOUT_DOMAINS, TRAIN_DOMAINS, dataset, mixed_sampler

        synth_sample = mixed_sampler(args.seed, TRAIN_DOMAINS, args.random_frac)
        if args.enum_aug_synth > 0:
            from .data import augment_enums
            from .synth import VOCAB

            base_synth = synth_sample

            def synth_sample():
                return augment_enums(base_synth(), rng, VOCAB, args.enum_aug_synth)
        if real:
            from .data import augment_enums
            from .synth import VOCAB

            def sample():
                if rng.random() < args.data_frac:
                    rec = rng.choice(rng.choice(real))
                    return augment_enums(rec, rng, VOCAB, args.enum_aug) if args.enum_aug > 0 else rec
                return synth_sample()
        else:
            sample = synth_sample
        held = dataset(args.eval, 10_000 + args.seed, TRAIN_DOMAINS)
    elif args.toy:
        sample = lambda: toy_example(rng)  # noqa: E731
        held_rng = random.Random(10_000 + args.seed)
        held = [toy_example(held_rng) for _ in range(args.eval)]
    else:
        recs = [r for f in real for r in f]
        rng.shuffle(recs)
        held, train = recs[: args.eval], recs[args.eval :]
        sample = lambda: rng.choice(train)  # noqa: E731

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)
    qat_step = int(args.steps * args.qat_from)
    ema_step = int(args.steps * (args.qat_from if args.ema_from is None else args.ema_from))
    ema: dict | None = None
    ckpt_path, start = args.out + ".ckpt", 0
    if args.resume:
        if os.path.exists(ckpt_path):
            ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            rng.setstate(ck["rng"])
            torch.set_rng_state(ck["torch_rng"].cpu())
            start = ck["step"]
            ema = ck.get("ema")
            if start > qat_step:
                model.set_qat(True)
            # The synthetic generator's own stream restarts, so a resumed run is not bit-identical to an unbroken one.
            print(f"resumed from {ckpt_path} at step {start}")
        else:
            print(f"no checkpoint at {ckpt_path}; starting from step 0")
    t0 = time.time()
    model.train()
    for step in range(start, args.steps):
        if args.ckpt_every and step > start and step % args.ckpt_every == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "rng": rng.getstate(), "torch_rng": torch.get_rng_state(), "step": step, "ema": ema}, ckpt_path + ".tmp")
            os.replace(ckpt_path + ".tmp", ckpt_path)
        if step == qat_step:
            model.set_qat(True)
            print(f"step {step}: quantization-aware training on")
        opt.zero_grad()
        total = 0.0
        parts: dict = {}
        for _ in range(args.accum):
            loss = loss_fn(model, encode_example(sample(), c), dev, parts) / args.accum
            loss.backward()
            total += float(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if args.ema and step >= ema_step:
            with torch.no_grad():
                if ema is None:
                    ema = {k: p.detach().clone() for k, p in model.named_parameters()}
                    print(f"step {step}: weight EMA on (decay {args.ema})")
                else:
                    for k, p in model.named_parameters():
                        ema[k].mul_(args.ema).add_(p.detach(), alpha=1 - args.ema)
        if step % 100 == 0 or step == args.steps - 1:
            pm = {k: sum(v) / len(v) for k, v in parts.items()}
            print(f"step {step:5d}  loss {total:.4f}  " + "  ".join(f"{k} {v:.3f}" for k, v in pm.items())
                  + f"  {time.time() - t0:.0f}s", flush=True)

    if ema is not None:
        # Swap in the averaged weights, then re-observe activation ranges for them:
        # the observers' absmax buffers were tracked on the live weights.
        with torch.no_grad():
            for k, p in model.named_parameters():
                p.copy_(ema[k])
            for _ in range(args.ema_recal):
                forward_logits(model, encode_example(sample(), c), dev)
        print(f"loaded EMA weights; re-observed activations on {args.ema_recal} documents")
    model.eval()
    torch.save({"config": c.to_dict(), "state": model.state_dict(), "qat": model.qat}, args.out + ".pt")
    data = export(model, args.out, meta={"trained_on": ("synth" if args.synth else "toy" if args.toy else "") + (" + " + ",".join(args.data) if args.data else ""), "steps": args.steps})
    print(f"exported {args.out} ({len(data) / 1e6:.2f} MB)")

    # Float vs integer agreement and engine accuracy on held-out data.
    rate, n = agreement(model, data, held, c, dev)
    print(f"float-vs-integer decision agreement: {rate:.3f} over {n} fields")
    if args.synth:
        from .evaluate import evaluate

        report = {"in_domain": evaluate(data, held),
                  "heldout_domain_job": evaluate(data, dataset(args.eval, 20_000 + args.seed, HELDOUT_DOMAINS))}
        for spec in args.eval_data:
            name, path = spec.split("=", 1)
            recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()][: args.eval]
            report[name] = evaluate(data, recs, check_threads=0)
        print(json.dumps(report, indent=1))
        with open(args.out + ".eval.json", "w") as f:
            json.dump(report, f, indent=1)
    else:
        print("integer engine on held-out:", evaluate_engine(data, held))
    if rate < args.min_agreement:
        raise SystemExit(f"export check failed: agreement {rate:.3f} < {args.min_agreement}")


if __name__ == "__main__":
    main()
