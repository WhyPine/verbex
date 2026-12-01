"""Converters from human-annotated public datasets to Verbex training records (data.py format).

Only labels that a human annotated are used, and every span label points at
bytes of the document that equal the annotated value (checked on conversion).
Anything that cannot be grounded that way becomes {"ignore": true}: excluded
from the loss, never guessed.

SQuAD 2.0 (CC BY-SA 4.0, rajpurkar/squad_v2)
    Document = paragraph. Up to `per_doc` of its questions become string leaves
    q0..qN whose description is the question. Answer -> span (first annotated
    answer); unanswerable (adversarially written) -> null, which teaches abstention.

MultiWOZ 2.2 (CC BY 4.0 data, budzianowski/multiwoz)
    Document = dialogue transcript up to and including a user turn. Schema = the
    informable slots of the dialogue's services (descriptions from schema.json).
    Labels = the annotated dialogue state at that turn: categorical slots ->
    enum choice (the annotators' canonical value, e.g. "centre" for "center");
    free-text slots -> the most recent annotated span whose value is in the
    state; slots not in the state -> null; "dontcare" or ungroundable -> ignore.

    python -m verbex_train.realdata squad    --src ../data/squad_v2/train.parquet --out ../data/real/squad_train.jsonl
    python -m verbex_train.realdata multiwoz --src ../data/multiwoz22 --split train --out ../data/real/mwoz_train.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random

MAX_SPAN = 64  # bytes; longer answers are ignored (Config.max_span)
MAX_DOC = 4000  # bytes; stays under max_doc_bytes (4096) so no windowing during training


def _b(s: str, char_idx: int) -> int:
    return len(s[:char_idx].encode("utf-8"))


# --------------------------------------------------------------------------- SQuAD 2.0


def squad(src: str, per_doc: int = 8, seed: int = 0) -> list[dict]:
    import pyarrow.parquet as pq

    rows = pq.read_table(src, columns=["context", "question", "answers"]).to_pylist()
    by_ctx: dict[str, list] = {}
    for r in rows:
        by_ctx.setdefault(r["context"], []).append(r)
    rng = random.Random(seed)
    out = []
    stats = {"span": 0, "null": 0, "ignore": 0}
    for ctx, qs in by_ctx.items():
        cb = ctx.encode("utf-8")
        if len(cb) > MAX_DOC:
            continue
        qs = qs[:]
        rng.shuffle(qs)
        for i in range(0, len(qs), per_doc):
            props, labels = {}, {}
            for j, q in enumerate(qs[i : i + per_doc]):
                key = f"q{j}"
                props[key] = {"type": "string", "description": q["question"].strip()}
                ans = q["answers"]
                if not ans["text"]:
                    labels[key] = None
                    stats["null"] += 1
                    continue
                t, a = ans["text"][0], ans["answer_start"][0]
                s, e = _b(ctx, a), _b(ctx, a + len(t))
                if cb[s:e].decode("utf-8") != t or not 0 < e - s <= MAX_SPAN:
                    labels[key] = {"ignore": True}
                    stats["ignore"] += 1
                else:
                    labels[key] = {"span": [s, e]}
                    stats["span"] += 1
            out.append({"text": ctx, "schema": {"type": "object", "properties": props}, "labels": labels,
                        "domain": "squad"})
    print(f"squad: {len(out)} documents, labels {stats}")
    return out


# --------------------------------------------------------------------------- MultiWOZ 2.2


def _load_schema(root: str) -> dict:
    slots = {}
    for svc in json.load(open(os.path.join(root, "schema.json"), encoding="utf-8")):
        for s in svc["slots"]:
            slots[s["name"]] = s
    return slots


def multiwoz(root: str, split: str, turns_per_dialogue: int = 3, seed: int = 0, null_enum_keep: float = 1.0) -> list[dict]:
    """Dialogue-state records. `null_enum_keep` < 1 drops that share of absent categorical slots from the schema
    (each kept with that probability) so enum leaves are not dominated by "absent" labels (DESIGN.md §11, E8)."""
    slot_info = _load_schema(root)
    dialogues = []
    for p in sorted(glob.glob(os.path.join(root, split, "dialogues_*.json"))):
        dialogues += json.load(open(p, encoding="utf-8"))
    # Informable slots = those that ever appear in a dialogue state (requestables like phone never do).
    informable = set()
    for d in dialogues:
        for t in d["turns"]:
            for f in t["frames"]:
                informable |= set(f.get("state", {}).get("slot_values", {}))
    rng = random.Random(seed)
    out = []
    stats = {"span": 0, "choice": 0, "null": 0, "ignore": 0}
    for d in dialogues:
        services = [s for s in d["services"]]
        keys = sorted(k for k in informable if k.split("-")[0] in services and k in slot_info)
        if not keys:
            continue
        user_turns = [i for i, t in enumerate(d["turns"]) if t["speaker"] == "USER"]
        picks = sorted(set(rng.sample(user_turns, min(turns_per_dialogue - 1, len(user_turns))) + [user_turns[-1]]))
        for ti in picks:
            text, offsets = "", []  # byte offset of each utterance in the transcript
            for t in d["turns"][: ti + 1]:
                prefix = "User: " if t["speaker"] == "USER" else "System: "
                offsets.append(len((text + prefix).encode("utf-8")))
                text += prefix + t["utterance"] + "\n"
            tb = text.encode("utf-8")
            if len(tb) > MAX_DOC:
                continue
            state = {}
            for f in d["turns"][ti]["frames"]:
                state.update(f.get("state", {}).get("slot_values", {}))
            # Latest annotated span per slot, as (byte start, byte end, value).
            spans: dict[str, list] = {}
            for k, t in enumerate(d["turns"][: ti + 1]):
                for f in t["frames"]:
                    for s in f.get("slots", []):
                        if "start" in s:
                            u = t["utterance"]
                            bs, be = offsets[k] + _b(u, s["start"]), offsets[k] + _b(u, s["exclusive_end"])
                            spans.setdefault(s["slot"], []).append((bs, be, s.get("value", u[s["start"]:s["exclusive_end"]])))
            props, labels = {}, {}
            for key in keys:
                info = slot_info[key]
                desc = info["description"] + " (as requested by the user)"
                cat = info["is_categorical"]
                props[key] = ({"type": "string", "enum": info["possible_values"], "description": desc} if cat
                              else {"type": "string", "description": desc})
                vals = state.get(key)
                if not vals and cat and null_enum_keep < 1 and rng.random() >= null_enum_keep:
                    del props[key]
                    stats["dropped"] = stats.get("dropped", 0) + 1
                    continue
                if not vals:
                    labels[key] = None
                    stats["null"] += 1
                    continue
                if "dontcare" in vals:
                    labels[key] = {"ignore": True}
                    stats["ignore"] += 1
                    continue
                if cat:
                    v = next((v for v in vals if v in info["possible_values"]), None)
                    labels[key] = {"choice": v} if v is not None else {"ignore": True}
                    stats["choice" if v is not None else "ignore"] += 1
                    continue
                hit = None
                for bs, be, v in reversed(spans.get(key, [])):
                    if tb[bs:be].decode("utf-8", "replace").lower() in {x.lower() for x in vals} and 0 < be - bs <= MAX_SPAN:
                        hit = [bs, be]
                        break
                labels[key] = {"span": hit} if hit else {"ignore": True}
                stats["span" if hit else "ignore"] += 1
            out.append({"text": text, "schema": {"type": "object", "properties": props}, "labels": labels,
                        "domain": "multiwoz"})
    print(f"multiwoz/{split}: {len(out)} documents from {len(dialogues)} dialogues, labels {stats}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["squad", "multiwoz"])
    ap.add_argument("--src", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--null-enum-keep", type=float, default=1.0,
                    help="multiwoz: keep each absent categorical slot with this probability (default: all)")
    args = ap.parse_args(argv)
    recs = squad(args.src, seed=args.seed) if args.kind == "squad" else multiwoz(args.src, args.split, seed=args.seed, null_enum_keep=args.null_enum_keep)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
