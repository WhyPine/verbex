"""Byte-level masked-span pretraining of the document encoder (DESIGN.md §8.1).

The encoder that extraction uses (byte + hashed n-gram embeddings, local
encoder, deterministic patching, global transformer, byte refinement) learns
to reconstruct corrupted spans of raw text. About 15% of bytes, in spans of
mean length 6, are replaced by 0xFF, a byte that never occurs in valid UTF-8
(and that the patcher classes as a word byte, so a masked span becomes
ordinary word-like patches). A linear head on the refined byte states predicts
the original bytes. Only the encoder is kept; the head is discarded.

Corpus: a directory or file list of .txt, .jsonl ({"text": ...}) or .parquet
(column "text") files.

    python -m verbex_train.pretrain --corpus data/fineweb --config small --steps 20000 --out pre.pt
    python -m verbex_train.train --synth --random-frac 0.5 --init pre.pt ...
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .hashing import ngram_ids_np
from .model import Config, VerbexModel
from .patching import patch_index_of_bytes, patch_starts

MASK_BYTE = 0xFF


def iter_texts(paths: list[str], part: str = "all", shard: tuple[int, int] = (0, 1), rng: random.Random | None = None):
    """`part`: "train" skips, and "eval" keeps only, the last row group of each
    parquet file, so a single-file corpus still has a held-out split."""
    for p in paths:
        if p.endswith(".parquet"):
            import pyarrow.parquet as pq

            pf = pq.ParquetFile(p)
            n = pf.num_row_groups
            groups = list({"all": range(n), "train": range(max(1, n - 1)), "eval": range(n - 1, n)}[part])
            if part != "eval":  # each worker reads its own row groups, in shuffled order
                groups = groups[shard[0]::shard[1]] or groups
                if rng is not None:
                    rng.shuffle(groups)
            for rg in groups:
                for t in pf.read_row_group(rg, columns=["text"]).column("text").to_pylist():
                    if t:
                        yield t
        elif p.endswith(".jsonl"):
            with open(p, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        t = json.loads(line).get("text")
                        if t:
                            yield t
        else:
            with open(p, encoding="utf-8", errors="replace") as f:
                yield f.read()


def corpus_files(spec: str) -> list[str]:
    if os.path.isdir(spec):
        files = []
        for ext in ("txt", "jsonl", "parquet", "md"):
            files += glob.glob(os.path.join(spec, "**", f"*.{ext}"), recursive=True)
        return sorted(files)
    return sorted(glob.glob(spec))


def corrupt(data: bytes, rng: random.Random, rate: float = 0.15, mean_span: float = 6.0):
    """Returns (corrupted bytes, bool mask of corrupted positions)."""
    n = len(data)
    arr = bytearray(data)
    m = np.zeros(n, dtype=bool)
    budget = max(1, int(n * rate))
    done = 0
    while done < budget:
        span = min(32, 1 + int(rng.expovariate(1.0 / mean_span)))
        s = rng.randrange(0, max(1, n - span))
        for i in range(s, min(n, s + span)):
            if not m[i]:
                m[i] = True
                arr[i] = MASK_BYTE
                done += 1
    return bytes(arr), m


class Chunks(IterableDataset):
    """Infinite stream of prepared training samples from the corpus files."""

    def __init__(self, files: list[str], c: Config, seq: int, seed: int, part: str = "all"):
        self.files, self.c, self.seq, self.seed, self.part = files, c, seq, seed, part

    def __iter__(self):
        wi = get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        rng = random.Random(self.seed * 1000 + wid)
        many = len(self.files) >= nw
        files = self.files[wid::nw] if many else self.files
        shard = (0, 1) if many else (wid, nw)
        while True:
            order = files[:]
            rng.shuffle(order)
            for text in iter_texts(order, self.part, shard, rng):
                b = text.encode("utf-8")
                # Random windows of `seq` bytes (documents shorter than that are used whole).
                for _ in range(max(1, len(b) // self.seq)):
                    s = rng.randrange(0, max(1, len(b) - self.seq + 1))
                    chunk = b[s : s + self.seq]
                    if len(chunk) < 32:
                        continue
                    yield self.prepare(chunk, rng)

    def prepare(self, chunk: bytes, rng: random.Random):
        c = self.c
        noisy, m = corrupt(chunk, rng)
        starts = patch_starts(noisy, c.p_max)
        return {
            "ids": torch.from_numpy(np.frombuffer(noisy, dtype=np.uint8).astype(np.int64)),
            "ngrams": torch.from_numpy(ngram_ids_np(noisy, c.ngram_min, c.ngram_max, c.buckets)),
            "patch_idx": torch.tensor(patch_index_of_bytes(starts, len(noisy)), dtype=torch.long),
            "n_patches": len(starts),
            "target": torch.from_numpy(np.frombuffer(chunk, dtype=np.uint8).astype(np.int64)),
            "masked": torch.from_numpy(m),
        }


def collate(items):
    B = len(items)
    T = max(len(it["ids"]) for it in items)
    K = items[0]["ngrams"].shape[0]
    out = {
        "ids": torch.zeros(B, T, dtype=torch.long),
        "ngrams": torch.full((B, K, T), -1, dtype=torch.long),
        "mask": torch.zeros(B, T, dtype=torch.bool),
        "patch_idx": torch.zeros(B, T, dtype=torch.long),
        "target": torch.zeros(B, T, dtype=torch.long),
        "masked": torch.zeros(B, T, dtype=torch.bool),
        "n_patches": [it["n_patches"] for it in items],
    }
    for i, it in enumerate(items):
        n = len(it["ids"])
        out["ids"][i, :n] = it["ids"]
        out["ngrams"][i, :, :n] = it["ngrams"]
        out["mask"][i, :n] = True
        out["patch_idx"][i, :n] = it["patch_idx"]
        out["target"][i, :n] = it["target"]
        out["masked"][i, :n] = it["masked"]
    return out


def step_loss(model, head, batch, dev):
    b = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        bytes_, _ = model.encode_docs(b["ids"], b["ngrams"], b["mask"], b["patch_idx"], b["n_patches"])
        logits = head(bytes_[b["masked"]]).float()
    tgt = b["target"][b["masked"]]
    loss = F.cross_entropy(logits, tgt)
    acc = (logits.argmax(-1) == tgt).float().mean()
    return loss, acc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="directory or glob of .txt/.jsonl/.parquet")
    ap.add_argument("--config", default="small")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=1000)
    args = ap.parse_args(argv)

    c = {"tiny": Config.tiny, "small": Config.small, "medium": Config.medium, "base": Config}[args.config]()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    files = corpus_files(args.corpus)
    if not files:
        raise SystemExit(f"no corpus files found at {args.corpus}")
    # Hold out the last file (or a fixed slice of a single file) for evaluation.
    if len(files) > 1:
        train_files, eval_files, tpart, epart = files[:-1], files[-1:], "all", "all"
    else:  # single file: hold out its last parquet row group
        train_files, eval_files, tpart, epart = files, files, "train", "eval"

    model = VerbexModel(c).to(dev)
    head = nn.Linear(c.d_local, 256).to(dev)
    params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    warm = max(1, args.steps // 50)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))

    loader = DataLoader(Chunks(train_files, c, args.seq, args.seed, tpart), batch_size=args.batch, collate_fn=collate,
                        num_workers=args.workers, persistent_workers=args.workers > 0, pin_memory=dev.type == "cuda")
    eval_ds = Chunks(eval_files, c, args.seq, 999, epart)
    eval_it = iter(eval_ds)
    eval_batches = [collate([next(eval_it) for _ in range(args.batch)]) for _ in range(4)]

    n_params = sum(p.numel() for p in model.parameters())
    print(f"pretraining {args.config} ({n_params / 1e6:.1f}M params) on {len(train_files)} files, device {dev}", flush=True)
    t0 = time.time()
    model.train()
    it = iter(loader)
    for step in range(args.steps):
        batch = next(it)
        loss, acc = step_loss(model, head, batch, dev)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0:
            print(f"step {step:6d}  loss {loss.item():.3f}  masked-byte acc {acc.item():.3f}  "
                  f"lr {sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s", flush=True)
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            model.eval()
            with torch.no_grad():
                ev = [step_loss(model, head, b, dev) for b in eval_batches]
            model.train()
            el = sum(float(l) for l, _ in ev) / len(ev)
            ea = sum(float(a) for _, a in ev) / len(ev)
            print(f"  eval step {step + 1}: loss {el:.3f}  masked-byte acc {ea:.3f}", flush=True)
            torch.save({"config": c.to_dict(), "state": model.state_dict(), "step": step + 1,
                        "eval": {"loss": el, "acc": ea}}, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
