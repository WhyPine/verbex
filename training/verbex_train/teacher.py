"""Teacher labelling: Claude labels raw documents, alignment makes the labels exact.

Input JSONL:  {"text": "...", "schema": {JSON Schema}}            (unlabelled)
Output JSONL: {"text", "schema", "labels"}  in the data.py format

For every leaf of the engine's compiled plan, Claude must return a *verbatim*
quote from the document (or null when the value is absent), plus an optional
longer evidence quote for disambiguation. Then:

* a quote that cannot be aligned to a unique byte span   -> leaf marked "ignore"
* a typed quote the engine cannot normalize (bad number) -> leaf marked "ignore"
* null                                                   -> null label (abstain)

"ignore" leaves are excluded from the loss: we never teach the model to point
at text that isn't there, and never teach it to abstain on a value that might
be present. Nothing is fuzzily matched.

    python -m verbex_train.teacher --input raw.jsonl --output labeled.jsonl
Requires `pip install anthropic` and Claude API credentials
(ANTHROPIC_API_KEY or an `ant auth login` profile).
"""

from __future__ import annotations

import argparse
import json
import sys

from .align import align

MODEL = "claude-opus-5-5"

SYSTEM = """You label documents for training an extraction model. You never infer, compute, translate or reformat values.

For each requested field, return:
- "quote": the exact substring of the document that states the value, copied character for character (same spelling, case, punctuation, currency symbols and spacing). Use the shortest substring that is the value itself, e.g. "$1,234.50" not "Total: $1,234.50".
- "evidence": a longer exact substring (about 3-12 words) that contains the quote and appears only once in the document, so the quote can be located unambiguously. Use null if the quote itself appears only once.
- For fields with listed options ("choices"), return "choice": the index of the matching option, and quote/evidence: the text that justifies it.
- If the document does not state the value, return quote, evidence and choice all null. Never guess. Leaving a field null is always better than an unsupported value.

Array fields are listed as slots path[0], path[1], ...: slot i is the i-th matching record in document order. Leave unused slots null."""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "fields": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "quote": {"type": ["string", "null"]},
                    "evidence": {"type": ["string", "null"]},
                    "choice": {"type": ["integer", "null"]},
                },
                "required": ["path", "quote", "evidence", "choice"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["fields"],
    "additionalProperties": False,
}


def _plan(schema: dict) -> list[dict]:
    from verbex import _verbex

    return json.loads(_verbex.compile_plan(json.dumps(schema)))["leaves"]


def _prompt(text: str, leaves: list[dict]) -> str:
    lines = []
    for l in leaves:
        desc = l["query"].split(" : ", 2)[1] if l["query"].count(" : ") >= 2 else ""
        line = f'- {l["path"]} ({l["kind"]})' + (f": {desc}" if desc else "")
        if l["candidates"]:
            opts = ", ".join(f"{i}={c['text']!r}" for i, c in enumerate(l["candidates"]))
            line += f"  choices: {opts}"
        lines.append(line)
    return f"<document>\n{text}\n</document>\n\nFields:\n" + "\n".join(lines)


def ask(client, text: str, leaves: list[dict], model: str = MODEL, effort: str = "medium") -> dict | None:
    """One labelling call. Returns the parsed response, or None on refusal."""
    response = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # re-run on a fallback model if the request is declined
        system=SYSTEM,
        messages=[{"role": "user", "content": _prompt(text, leaves)}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": RESPONSE_SCHEMA}},
    )
    if response.stop_reason == "refusal":
        return None
    return json.loads(next(b.text for b in response.content if b.type == "text"))


def to_labels(text: str, schema: dict, leaves: list[dict], answer: dict) -> tuple[dict, dict]:
    """Converts Claude's answer to exact labels. Returns (labels, stats)."""
    from verbex import _verbex

    sj = json.dumps(schema)
    by_path = {f["path"]: f for f in answer.get("fields", [])}
    labels: dict = {}
    stats = {"span": 0, "choice": 0, "null": 0, "ignored": 0}
    tb = text.encode("utf-8")
    for leaf in leaves:
        f = by_path.get(leaf["path"])
        if f is None:
            labels[leaf["path"]] = {"ignore": True}
            stats["ignored"] += 1
            continue
        if leaf["candidates"]:
            k = f.get("choice")
            if k is None:
                labels[leaf["path"]] = None
                stats["null"] += 1
            elif isinstance(k, int) and 0 <= k < len(leaf["candidates"]):
                labels[leaf["path"]] = {"choice": leaf["candidates"][k]["value"]}
                stats["choice"] += 1
            else:
                labels[leaf["path"]] = {"ignore": True}
                stats["ignored"] += 1
            continue
        q = f.get("quote")
        if not q:
            labels[leaf["path"]] = None
            stats["null"] += 1
            continue
        span = align(text, q, f.get("evidence"))
        ok = span is not None and _verbex.normalize_leaf(sj, leaf["path"], tb[span[0] : span[1]].decode("utf-8")) is not None
        if ok:
            labels[leaf["path"]] = {"span": list(span)}
            stats["span"] += 1
        else:
            labels[leaf["path"]] = {"ignore": True}
            stats["ignored"] += 1
    return labels, stats


def label_record(client, rec: dict, model: str = MODEL, effort: str = "medium") -> tuple[dict | None, dict]:
    leaves = _plan(rec["schema"])
    answer = ask(client, rec["text"], leaves, model, effort)
    if answer is None:
        return None, {"refused": 1}
    labels, stats = to_labels(rec["text"], rec["schema"], leaves, answer)
    return {"text": rec["text"], "schema": rec["schema"], "labels": labels}, stats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--limit", type=int)
    args = ap.parse_args(argv)

    import anthropic

    client = anthropic.Anthropic()
    done = -1
    try:  # resume after the last input line already labelled
        with open(args.output, encoding="utf-8") as f:
            done = max((json.loads(l).get("source_line", -1) for l in f if l.strip()), default=-1)
    except FileNotFoundError:
        pass
    totals: dict = {}
    with open(args.input, encoding="utf-8") as fin, open(args.output, "a", encoding="utf-8") as fout:
        for i, line in enumerate(fin):
            if not line.strip() or i <= done:
                continue
            if args.limit is not None and i >= args.limit:
                break
            try:
                out, stats = label_record(client, json.loads(line), args.model, args.effort)
            except anthropic.RateLimitError:
                print(f"rate limited at record {i}; rerun to resume", file=sys.stderr)
                break
            except anthropic.APIStatusError as e:
                print(f"record {i}: API error {e.status_code}; skipped", file=sys.stderr)
                continue
            for k, v in stats.items():
                totals[k] = totals.get(k, 0) + v
            if out is not None:
                out["source_line"] = i
                fout.write(json.dumps(out, ensure_ascii=False) + "\n")
                fout.flush()
    print(json.dumps(totals))


if __name__ == "__main__":
    main()
