"""Distil GLiNER2 into Verbex training records: real text, varied field inventories.

    python scripts/distill_gliner2.py --corpus ../data/fineweb-edu/000_00000.parquet \
        --n 20000 --out ../data/real/distill_fw.jsonl --device cuda

For each text window, GLiNER2 (Apache-2.0) is asked for a random subset of a
generic field inventory. Answers it is confident in (>= --pos) become span
labels, given as UTF-8 byte offsets as data.py expects. Fields it does not
return at all become null labels. Answers between --low and --pos are marked
`ignore`, so they are left out of the loss. Only extractive kinds (string,
number, integer, date) are distilled, because GLiNER2 always answers a
`choices` field and its enum/boolean nulls cannot be trusted.

No field name or description uses a word of the held-out `job` domain
(synth.JOB_WORDS), so job stays a zero-shot test.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time

from verbex_train.synth import JOB_WORDS

# (key words, description, kind)
INVENTORY = [
    ("person name", "name of a person mentioned", "string"),
    ("author", "person who wrote the text or work", "string"),
    ("organization", "name of an organization or institution", "string"),
    ("country", "name of a country", "string"),
    ("town", "name of a town or urban area", "string"),
    ("place", "a geographic place or region", "string"),
    ("river", "name of a river or body of water", "string"),
    ("species", "name of a plant or animal species", "string"),
    ("disease", "name of a disease or medical condition", "string"),
    ("drug", "name of a medicine or drug", "string"),
    ("chemical", "name of a chemical substance or element", "string"),
    ("language", "a human language", "string"),
    ("book", "the name of a book", "string"),
    ("film", "the name of a film or show", "string"),
    ("event", "name of a historical or public event", "string"),
    ("war", "name of a war or battle", "string"),
    ("law", "name of a law, act or treaty", "string"),
    ("university", "name of a university or school", "string"),
    ("product", "name of a commercial product", "string"),
    ("software", "name of a software program or app", "string"),
    ("website", "a website address or URL", "string"),
    ("email", "an email address", "string"),
    ("phone", "a phone number", "string"),
    ("sport", "name of a sport", "string"),
    ("team", "name of a sports team", "string"),
    ("religion", "name of a religion or faith", "string"),
    ("nationality", "a nationality or ethnic group", "string"),
    ("scientist", "name of a scientist or researcher", "string"),
    ("leader", "name of a political leader", "string"),
    ("artist", "name of an artist or musician", "string"),
    ("planet", "name of a planet, star or moon", "string"),
    ("theory", "name of a scientific theory or concept", "string"),
    ("instrument", "name of a musical instrument", "string"),
    ("dish", "name of a food or dish", "string"),
    ("ingredient", "an ingredient used in cooking", "string"),
    ("brand", "a brand name", "string"),
    ("journal", "name of a journal, newspaper or magazine", "string"),
    ("degree", "an academic degree or qualification", "string"),
    ("symptom", "a symptom of an illness", "string"),
    ("unit", "a unit of measurement", "string"),
    ("population", "number of people living somewhere", "integer"),
    ("year", "a calendar year", "integer"),
    ("founding year", "year something was founded or established", "integer"),
    ("birth year", "year a person was born", "integer"),
    ("death year", "year a person died", "integer"),
    ("century", "a century mentioned", "string"),
    ("age", "age of a person in whole numbers", "integer"),
    ("count", "a count of items or people", "integer"),
    ("participants", "number of participants in a study", "integer"),
    ("page count", "number of pages", "integer"),
    ("children", "number of children", "integer"),
    ("members", "number of members", "integer"),
    ("chapter", "chapter number", "integer"),
    ("rank", "rank or place in a list", "integer"),
    ("episodes", "number of episodes", "integer"),
    ("floors", "number of floors or storeys", "integer"),
    ("players", "number of players", "integer"),
    ("steps", "number of steps in a process", "integer"),
    ("months", "number of months", "integer"),
    ("days", "number of days", "integer"),
    ("percentage", "a percentage value", "number"),
    ("price", "a price or cost", "number"),
    ("money", "an amount of money", "number"),
    ("temperature", "a temperature value", "number"),
    ("distance", "a distance or length", "number"),
    ("height", "a height value", "number"),
    ("weight", "a weight or mass", "number"),
    ("area", "an area or surface size", "number"),
    ("speed", "a speed value", "number"),
    ("dose", "a dose of a medicine", "number"),
    ("ratio", "a ratio or rate", "number"),
    ("duration", "length of a period, in units", "number"),
    ("birthday", "day a person was born", "date"),
    ("deadline", "a deadline or due day", "date"),
    ("event day", "calendar day of an event", "date"),
    ("publication day", "day something was published", "date"),
    ("release day", "day something was released", "date"),
    ("signing day", "day an agreement was signed", "date"),
]


def _clean(words: str) -> bool:
    return not any(w in JOB_WORDS for w in re.findall(r"[a-z]+", words.lower()))


INVENTORY = [f for f in INVENTORY if _clean(f[0]) and _clean(f[1])]
SCHEMA_KIND = {"string": {"type": "string"}, "number": {"type": "number"},
               "integer": {"type": "integer"}, "date": {"type": "string", "format": "date"}}


def windows(paths, rng, max_chars):
    import pyarrow.parquet as pq

    for p in paths:
        pf = pq.ParquetFile(p)
        groups = list(range(pf.num_row_groups))
        rng.shuffle(groups)
        for g in groups:
            for text in pf.read_row_group(g, columns=["text"]).column("text").to_pylist():
                if len(text) < 200:
                    continue
                start = rng.randrange(max(1, len(text) - max_chars)) if len(text) > max_chars else 0
                w = text[start:start + max_chars]
                if start:
                    cut = w.find(". ")
                    w = w[cut + 2:] if 0 <= cut < 200 else w
                end = w.rfind(". ")
                if end > 200:
                    w = w[:end + 1]
                if len(w) >= 200:
                    yield w


def key_for(rng, words):
    ws = words.split()
    return ws[0] + "".join(x.title() for x in ws[1:]) if rng.random() < 0.3 else "_".join(ws)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fields", type=int, default=20, help="fields asked per document")
    ap.add_argument("--keep", type=int, default=8, help="fields kept per document: all answered ones, then absent ones")
    ap.add_argument("--pos", type=float, default=0.85)
    ap.add_argument("--low", type=float, default=0.3)
    ap.add_argument("--max-chars", type=int, default=1200)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    import torch
    from gliner2 import GLiNER2
    from verbex import _verbex as vx

    rng = random.Random(args.seed)
    model = GLiNER2.from_pretrained("fastino/gliner2-base-v1")
    model.to(args.device)
    model.eval()
    kept = pos = nul = ign = 0
    t0 = time.time()
    with open(args.out, "w", encoding="utf-8") as out, torch.inference_mode():
        for text in windows(args.corpus, rng, args.max_chars):
            fields = rng.sample(INVENTORY, min(args.fields, len(INVENTORY)))
            keys = {}
            for words, desc, kind in fields:
                k = key_for(rng, words)
                keys[k] = (desc, kind)
            specs = [{"name": k, "dtype": "str", "description": d} for k, (d, _) in keys.items()]
            res = model.extract_json(text, {"r": specs}, threshold=args.low, include_confidence=True, include_spans=True)
            row = (res.get("r") or [{}])[0] or {}
            props, labels = {}, {}
            for k, (desc, kind) in keys.items():
                schema = dict(SCHEMA_KIND[kind])
                if rng.random() < 0.8:
                    schema["description"] = desc
                props[k] = schema
            sj = json.dumps({"type": "object", "properties": props})
            for k, (desc, kind) in keys.items():
                v = row.get(k)
                if isinstance(v, list):
                    v = v[0] if v else None
                if not v:
                    labels[k] = None
                elif v["confidence"] < args.pos:
                    labels[k] = {"ignore": True}
                else:
                    s = len(text[: v["start"]].encode("utf-8"))
                    e = s + len(text[v["start"]: v["end"]].encode("utf-8"))
                    ok = e > s and vx.normalize_leaf(sj, k, text[v["start"]: v["end"]]) is not None
                    labels[k] = {"span": [s, e]} if ok else {"ignore": True}
            n_pos = sum(isinstance(l, dict) and "span" in l for l in labels.values())
            if not n_pos:
                continue
            # Keep every answered field, and enough absent ones to fill --keep.
            answered = [k for k, l in labels.items() if l is not None]
            absent = [k for k, l in labels.items() if l is None]
            chosen = answered + rng.sample(absent, max(0, min(len(absent), args.keep - len(answered))))
            rng.shuffle(chosen)
            props = {k: props[k] for k in chosen}
            labels = {k: labels[k] for k in chosen}
            pos += n_pos
            nul += sum(l is None for l in labels.values())
            ign += sum(bool(isinstance(l, dict) and l.get("ignore")) for l in labels.values())
            out.write(json.dumps({"text": text, "schema": {"type": "object", "properties": props}, "labels": labels}) + "\n")
            kept += 1
            if kept % 500 == 0:
                print(f"{kept} docs  {pos} spans  {nul} nulls  {ign} ignored  {time.time() - t0:.0f}s", flush=True)
            if kept >= args.n:
                break
    print(f"done: {kept} docs  {pos} spans  {nul} nulls  {ign} ignored  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
