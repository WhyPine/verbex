"""Training examples: JSONL records -> tensors.

Record format (one JSON object per line)::

    {
      "text": "...",
      "schema": { JSON Schema },
      "labels": {
        "<leaf path>": {"span": [start_byte, end_byte]}   # extractive leaf
                     | {"choice": <enum value or bool>}   # enum / boolean leaf
                     | null                               # absent -> model must abstain
                     | {"ignore": true}                   # unknown -> excluded from the loss
      }
    }

Leaves missing from `labels` are treated as null. Leaf paths and query strings
come from the engine's own schema compiler (`verbex._verbex.compile_plan`), so
training and inference see byte-identical queries.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass

import torch

from .hashing import ngram_ids
from .model import Config
from .patching import patch_index_of_bytes, patch_starts


def compile_plan(schema: dict) -> dict:
    from verbex import _verbex  # the engine is the single source of truth

    return json.loads(_verbex.compile_plan(json.dumps(schema)))


def encode_bytes(b: bytes, c: Config) -> tuple[torch.Tensor, torch.Tensor]:
    ids = torch.tensor(list(b), dtype=torch.long)
    ng = torch.tensor(ngram_ids(b, c.ngram_min, c.ngram_max, c.buckets), dtype=torch.long).view(c.n_ngrams, len(b))
    return ids, ng


def encode_batch(items: list[bytes], c: Config) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pads byte strings into [N,T] ids, [N,K,T] n-grams, [N,T] mask (T >= 1)."""
    T = max(1, max(len(x) for x in items))
    ids = torch.zeros(len(items), T, dtype=torch.long)
    ng = torch.full((len(items), c.n_ngrams, T), -1, dtype=torch.long)
    mask = torch.zeros(len(items), T, dtype=torch.bool)
    for i, b in enumerate(items):
        if not b:
            continue
        a, g = encode_bytes(b, c)
        ids[i, : len(b)] = a
        ng[i, :, : len(b)] = g
        mask[i, : len(b)] = True
    return ids, ng, mask


@dataclass
class Encoded:
    ids: torch.Tensor
    ngrams: torch.Tensor
    patch_idx: torch.Tensor
    n_patches: int
    q_ids: torch.Tensor
    q_ngrams: torch.Tensor
    q_mask: torch.Tensor
    span_leaves: list[int]          # indices into leaves
    span_targets: list[tuple[int, int] | None]  # (start, end_inclusive) or None
    choice_leaves: list[int]
    choice_cands: list[list[int]]   # candidate ids into `cand_texts`
    choice_targets: list[int]       # 0 = null, k+1 = candidate k
    cand_texts: list[bytes]
    leaves: list[dict]


def encode_example(rec: dict, c: Config) -> Encoded:
    text = rec["text"].encode("utf-8")[: c.max_doc_bytes]
    plan = compile_plan(rec["schema"])
    labels = rec.get("labels", {})
    ids, ng = encode_bytes(text, c)
    starts = patch_starts(text, c.p_max)
    pidx = torch.tensor(patch_index_of_bytes(starts, len(text)), dtype=torch.long)
    queries = [l["query"].encode("utf-8")[: c.max_query_bytes] for l in plan["leaves"]]
    q_ids, q_ng, q_mask = encode_batch(queries, c)

    span_leaves, span_targets, choice_leaves, choice_cands, choice_targets = [], [], [], [], []
    cand_index: dict[bytes, int] = {}
    for i, leaf in enumerate(plan["leaves"]):
        lab = labels.get(leaf["path"])
        if isinstance(lab, dict) and lab.get("ignore"):
            continue  # unalignable teacher label: excluded from the loss
        if leaf["candidates"]:
            cids = []
            for cand in leaf["candidates"]:
                tb = cand["text"].encode("utf-8")[: c.max_query_bytes]
                cids.append(cand_index.setdefault(tb, len(cand_index)))
            target = 0
            if lab is not None and "choice" in lab:
                vals = [cand["value"] for cand in leaf["candidates"]]
                if lab["choice"] in vals:
                    target = vals.index(lab["choice"]) + 1
            choice_leaves.append(i)
            choice_cands.append(cids)
            choice_targets.append(target)
        else:
            tgt = None
            if lab is not None and "span" in lab:
                s, e = lab["span"]
                if 0 <= s < e <= len(text) and e - s <= c.max_span:
                    tgt = (s, e - 1)
            span_leaves.append(i)
            span_targets.append(tgt)
    return Encoded(ids, ng, pidx, len(starts), q_ids, q_ng, q_mask, span_leaves, span_targets,
                   choice_leaves, choice_cands, choice_targets, list(cand_index), plan["leaves"])


# ---------------------------------------------------------------------------
# Synthetic toy data (smoke tests and pipeline checks only)
# ---------------------------------------------------------------------------

_FIRST = ["Ana", "Bo", "Chen", "Dana", "Eli", "Fatima", "Goran", "Hana", "Ivo", "Jun", "Kofi", "Lena"]
_LAST = ["Ito", "Diaz", "Novak", "Okafor", "Smith", "Weber", "Kim", "Rossi", "Haddad", "Berg"]
_CITY = ["Lyon", "Osaka", "Lagos", "Quito", "Oslo", "Perth", "Austin", "Porto", "Graz", "Accra"]
_STATUS = ["paid", "unpaid", "overdue"]

TOY_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "description": "Customer full name"},
        "city": {"type": "string", "description": "City of residence"},
        "amount": {"type": "number", "description": "Amount due"},
        "status": {"enum": _STATUS, "description": "Payment status"},
    },
}


def toy_example(rng: random.Random) -> dict:
    """A small 'customer note' with some fields randomly absent (labelled null)."""
    name = f"{rng.choice(_FIRST)} {rng.choice(_LAST)}"
    city = rng.choice(_CITY)
    amount = f"{rng.randint(1, 9999)}.{rng.randint(0, 99):02d}"
    status = rng.choice(_STATUS)
    parts, present = [], {}
    order = ["name", "city", "amount", "status"]
    rng.shuffle(order)
    for key in order:
        if rng.random() < 0.3:
            continue  # absent -> null label
        if key == "name":
            parts.append(rng.choice(["Customer: ", "Name: ", "Client "]) + name + ".")
            present["name"] = name
        elif key == "city":
            parts.append(rng.choice(["Lives in ", "City: ", "Based in "]) + city + ".")
            present["city"] = city
        elif key == "amount":
            parts.append(rng.choice(["Amount due: $", "Owes $", "Balance $"]) + amount + ".")
            present["amount"] = amount
        else:
            parts.append(f"Status: {status}.")
            present["status"] = status
    if rng.random() < 0.5:
        parts.insert(rng.randrange(len(parts) + 1), rng.choice(["Ticket #4471 opened.", "Call back Monday.", "See attached."]))
    text = " ".join(parts)
    labels: dict = {}
    b = text.encode()
    for key in ("name", "city", "amount"):
        if key in present:
            s = b.find(present[key].encode())
            labels[key] = {"span": [s, s + len(present[key].encode())]}
        else:
            labels[key] = None
    labels["status"] = {"choice": present["status"]} if "status" in present else None
    return {"text": text, "schema": TOY_SCHEMA, "labels": labels}
