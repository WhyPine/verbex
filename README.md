# verbex

**Deterministic, hallucination-free text-to-JSON extraction that runs anywhere.**

Verbex is a small, tokenizer-free (byte-level) model plus an integer-only engine. It turns unstructured text into JSON that matches your schema, and it has three properties that generative LLMs can't offer:

1. **It never invents text values.** The model can only point at byte ranges in the input or pick an enum option. It has no way to write characters. Every value comes with its byte offsets.
2. **Its output is always schema-valid.** Code assembles the JSON; the model never writes JSON syntax.
3. **One input gives one output, on every platform.** The engine uses integer arithmetic only, so the same model, schema and text give bit-identical output on x86, ARM and WASM. CI pins a golden hash.

It doesn't chat, follow instructions or summarize. If a value isn't written in the text, the field comes back `null`.

> **Status:** v0.3. The engine, schema compiler, bindings, long-document windowing, abstention calibration and the training/export pipeline all work end to end. **No production model has been trained yet**, so the only models are random test models and a toy model trained on synthetic data. See [docs/DESIGN.md](docs/DESIGN.md).

## Use it

```python
from typing import Optional
from pydantic import BaseModel, Field
from verbex import Extractor

class Invoice(BaseModel):
    vendor: Optional[str] = Field(None, description="Seller name")
    total: Optional[float] = Field(None, description="Amount due")
    due: Optional[str] = Field(None, description="Due date", json_schema_extra={"format": "date"})

ex = Extractor("verbex-base.vbx")
r = ex.extract("ACME Corp … Total due: $1,234.50 by March 12, 2024", Invoice)
r.data         # {'vendor': 'ACME Corp', 'total': Decimal('1234.5'), 'due': '2024-03-12'}
r.provenance   # [Provenance(path='vendor', start=0, end=9, text='ACME Corp'), ...]
r.output_hash  # identical on every machine
```

```js
import init, { Extractor } from "verbex";   // wasm-pack build crates/verbex-wasm --target web
await init();
const ex = new Extractor(modelBytes);
const { data, provenance } = JSON.parse(ex.extract(text, JSON.stringify(schema)));
```

```sh
verbex extract --model verbex-base.vbx --schema invoice.schema.json --input doc.txt
```

```c
#include "verbex.h"   /* link with -lverbex_c (crates/verbex-ffi) */
VerbexExtractor *ex = verbex_extractor_open("verbex-base.vbx", &err);
char *json = verbex_extract(ex, (const uint8_t *)text, strlen(text), schema_json, &err);
verbex_string_free(json);
```

```rust
let ex = verbex_core::Extractor::from_file("verbex-base.vbx")?;
let out = ex.extract(text, schema_json)?;
```

Schemas can be JSON Schema (a documented subset), Pydantic v2 models, or Zod (via `zod-to-json-schema`). Anything the schema compiler doesn't support is rejected with an error instead of being silently reinterpreted.

### In pipelines

Your schema is the contract. Verbex never returns a value that breaks it:

- **Constraints are enforced:** `minimum`/`maximum`, `minLength`/`maxLength` and `pattern` (regex) are checked exactly. A value that fails them becomes `null`, with a warning. For example, `Field(pattern=r"^INV-\d{4}$")` means an invoice number is either well-formed or absent.
- **Completeness is machine-readable:** `missing_required` lists the `required` fields that came out null. `result.complete` in Python is `True` when there are none, so complete records can flow straight through and the rest can go to review:

```python
r = ex.extract(email_text, Invoice)
if r.complete:
    post_to_erp(r.data)          # every required field present and valid
else:
    send_to_review(r.data, r.missing_required, r.provenance)
```

- **The CLI can gate on it:** `verbex extract --strict ...` still prints the result but exits with code **3** when required fields are missing. Shell pipelines and CI jobs can branch on that exit code.
- **Batch mode:** `verbex batch --model m.vbx --schema invoice.schema.json --input docs.jsonl > results.jsonl` reads one `{"id": ..., "text": ...}` object, or a bare JSON string, per line. It writes one result per line in input order: `{"line": N, "id": ..., "result": {...}}`, or `{"line": N, "id": ..., "error": "..."}` for a bad line, without stopping the batch. A summary (complete / incomplete / failed) goes to stderr. The exit code is 1 if any line failed, or 3 with `--strict` if any result is incomplete. Use `--text-key` and `--id-key` for other field names.
- **Results are reproducible:** `output_hash` is identical for identical input on every machine, and `run_id` keys a cache, so re-running a batch is idempotent.

## Performance

At base size (random weights, 16-thread x86-64), a 1 KB document with 10 fields takes about 0.2–0.3 s and a 4 KB document about 1.2 s. Documents longer than 8 KB are split into overlapping windows. Thread count and SIMD level never change the output; see [DESIGN.md §4.5](docs/DESIGN.md).

## Layout

| Path | What |
|---|---|
| `crates/verbex-core` | Integer engine, schema compiler, output assembly, canonical JSON |
| `crates/verbex-cli` | `verbex` binary: `extract`, `plan`, `spec`, `bench`, `random-model`, `hash-suite` |
| `crates/verbex-py` | Python wheel (PyO3 + maturin) |
| `crates/verbex-wasm` | npm package (wasm-bindgen) |
| `crates/verbex-ffi` | C ABI and header (`verbex.h`, library `verbex_c`) for any language with a C FFI |
| `training/` | PyTorch twin of the engine with quantization-aware training, label alignment, exporter to `.vbx` |
| `tests/` | Shared Rust↔Python vectors and the determinism suite |

## Develop

```powershell
cargo test                                              # engine + golden determinism digest
python -m venv .venv; .venv\Scripts\activate
pip install maturin pytest numpy pydantic torch
cd crates/verbex-py; maturin develop --release; cd ../..
pip install -e training; cd training; pytest -q
python -m verbex_train.train --toy --config tiny --steps 1200 --out ../target/toy.vbx
```

The toy run trains a tiny model on synthetic customer notes, exports it to integer form, then reports how often the float and integer models agree and how accurate the Rust engine is on held-out data. It fails if agreement drops below 95%. Then calibrate the abstention margins:

```powershell
python -m verbex_train.calibrate --model ../target/toy.vbx --toy 400 --precision 0.995 --out ../target/toy.cal.vbx
```

## License

Apache-2.0
