"""Turn CUAD v1 (510 commercial contracts, CC-BY-4.0) into Verbex records.

    python scripts/cuad_to_records.py ../data/cuad/CUAD_v1.json --out ../data/cuad

Two realistic business tasks, each a window of the contract that a pipeline
would feed to an extractor:

* `cover`: the first --cover-chars characters. Fields: document_name, party,
  agreement_date, effective_date.
* `law`: about --law-chars characters around the governing-law clause, or a
  random window of a contract that has none. Field: governing_law (the
  jurisdiction only, e.g. "Delaware").

Labels come from the lawyers' spans. Short values are cut out of longer
clauses deterministically: a date pattern inside an Effective Date clause,
the jurisdiction after "laws of" inside a Governing Law clause. A field whose
answer exists but lies outside the window, or cannot be cut out, is marked
`ignore`. A field the contract has no answer for is null. Several acceptable
answers (every labelled party mention) go in `alts` as byte spans.

Contracts are split by a fixed hash of the title: about 110 test contracts,
the rest train.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re

MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
DATE = re.compile(
    rf"\b(?:\d{{1,2}}(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?{MONTH},?\s+\d{{4}}"
    rf"|{MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}"
    rf"|\d{{1,2}}/\d{{1,2}}/\d{{2,4}})"
)
LAW = re.compile(
    r"laws?\s+(?:in\s+force\s+in\s+|of\s+)(?:the\s+)?(?:State\s+of\s+|Commonwealth\s+of\s+|Province\s+of\s+|Republic\s+of\s+|Kingdom\s+of\s+)?"
    r"([A-Z][A-Za-z]+(?:\s+(?:[A-Z][A-Za-z]+|and|of))*?(?:\s+[A-Z][A-Za-z]+)?)(?=[\s,.;:()]|$)"
)
SCHEMAS = {
    "cover": {"type": "object", "properties": {
        "document_name": {"type": "string", "description": "Title of the agreement"},
        "party": {"type": "string", "description": "A party to the agreement"},
        "agreement_date": {"type": "string", "description": "Date the agreement was made or signed"},
        "effective_date": {"type": "string", "description": "Date the agreement takes effect"},
    }},
    "law": {"type": "object", "properties": {
        "governing_law": {"type": "string", "description": "Jurisdiction whose law governs the agreement"},
    }},
}
CATS = {"document_name": "Document Name", "party": "Parties", "agreement_date": "Agreement Date",
        "effective_date": "Effective Date", "governing_law": "Governing Law"}


def answers(doc) -> dict[str, list[tuple[int, int, str]]]:
    out = {}
    for q in doc["paragraphs"][0]["qas"]:
        cat = q["id"].split("__")[-1]
        out[cat] = [(a["answer_start"], a["answer_start"] + len(a["text"]), a["text"]) for a in q["answers"]]
    return out


def short_spans(field, spans):
    """Character spans of the short value for `field`, cut out of the gold spans."""
    out = []
    for s, e, t in spans:
        if field in ("document_name", "party"):
            t2 = t.rstrip(" .,:;\"'")
            lead = len(t) - len(t.lstrip(" \"'"))
            if 0 < len(t2) - lead <= 80:
                out.append((s + lead, s + len(t2)))
        elif field in ("agreement_date", "effective_date"):
            out += [(s + m.start(), s + m.end()) for m in DATE.finditer(t)]
        elif field == "governing_law":
            out += [(s + m.start(1), s + m.end(1)) for m in LAW.finditer(t)]
    return out


def record(text, offset, schema_name, fields, ans):
    tb = text.encode("utf-8")
    labels = {}
    for f in fields:
        gold = ans.get(CATS[f], [])
        if not gold:
            labels[f] = None
            continue
        inside = [(s - offset, e - offset) for s, e in short_spans(f, gold) if s >= offset and e <= offset + len(text)]
        if not inside:
            labels[f] = {"ignore": True}
            continue
        inside.sort()
        byte = [[len(text[:s].encode("utf-8")), len(text[:e].encode("utf-8"))] for s, e in inside]
        assert tb[byte[0][0]:byte[0][1]].decode("utf-8") == text[inside[0][0]:inside[0][1]]
        labels[f] = {"span": byte[0], "alts": byte}
    return {"text": text, "schema": SCHEMAS[schema_name], "labels": labels}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cuad")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cover-chars", type=int, default=3000)
    ap.add_argument("--law-chars", type=int, default=2000)
    ap.add_argument("--test-frac", type=float, default=0.215)
    args = ap.parse_args(argv)

    docs = json.load(open(args.cuad, encoding="utf-8"))["data"]
    split = {"train": [], "test": []}
    stats = {"train": [0, 0], "test": [0, 0]}
    for doc in docs:
        h = int(hashlib.sha256(doc["title"].encode()).hexdigest(), 16)
        part = "test" if (h % 1000) / 1000 < args.test_frac else "train"
        rng = random.Random(h)
        ctx = doc["paragraphs"][0]["context"]
        ans = answers(doc)
        cover = ctx[: args.cover_chars]
        cut = cover.rfind("\n")
        cover = cover[:cut] if cut > args.cover_chars // 2 else cover
        split[part].append(record(cover, 0, "cover", ["document_name", "party", "agreement_date", "effective_date"], ans))
        law = ans.get("Governing Law", [])
        if law:
            s = max(0, law[0][0] - rng.randint(200, args.law_chars - 400))
        else:
            s = rng.randrange(max(1, len(ctx) - args.law_chars))
        split[part].append(record(ctx[s: s + args.law_chars], s, "law", ["governing_law"], ans))
        stats[part][0] += 1
    for part, recs in split.items():
        with open(f"{args.out}/cuad_{part}.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        kinds = {}
        for r in recs:
            for k, l in r["labels"].items():
                kinds.setdefault(k, [0, 0, 0])[0 if l is None else 1 if "span" in l else 2] += 1
        print(part, stats[part][0], "contracts", len(recs), "records", {k: dict(zip(["null", "span", "ignore"], v)) for k, v in kinds.items()})


if __name__ == "__main__":
    main()
