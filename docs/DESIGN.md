# Verbex: design

**Status:** draft v0.2 (2026-11-29). This scaffold implements the inference engine, the schema compiler, output assembly, and the training/export skeleton. No model has been trained yet.

Verbex is a small model, plus an engine around it, that does exactly one thing: it turns unstructured text into JSON that matches a schema you give it. It cannot chat or write prose. It also cannot output a text value that does not appear in the input.

```text
extract(text, schema) -> { data, provenance, warnings, output_hash }
```

The same API exists in Rust, Python, JavaScript/WASM and a CLI, and every binding runs the same Rust core.

---

## 1. Goals and non-goals

### Goals (each one can be tested)

| ID | Guarantee | How it is enforced |
|----|-----------|--------------------|
| G1 | **Never invents a text value.** Every non-null string, number or date is the exact byte span of the input it was read from (numbers and dates are then converted by fixed code). | The model's output space for these fields contains nothing except `null` and byte ranges (start, end) into the input. The model has no way to write characters, so there is nothing it could invent. |
| G2 | **Always schema-valid.** | The JSON is assembled by code from a compiled plan of the schema. The model never writes JSON syntax. |
| G3 | **One output per input, on every platform.** For the same model file, schema and input, the output bytes are identical on x86-64, AArch64 and wasm32. | Inference uses integer arithmetic only. Integer addition is associative, so SIMD width, thread count and summation order cannot change a result. The engine never evaluates a floating-point function; every non-linear function is a lookup table stored in the model file. A CI matrix compares output hashes across platforms. |
| G4 | **Abstains rather than guesses.** | Every field can be null, and `required` in the schema never forces a value. A field is filled only when the best span's score beats the null score by a margin that was calibrated in advance. |
| G5 | **Plug and play.** | A single `extract(text, schema)` call. The schema can be JSON Schema (draft 2020-12 subset), Pydantic or Zod. It ships as a `pip` wheel, an `npm` package, a crate, a C ABI and a single static CLI binary. |
| G6 | **Runs anywhere.** | The target is about 100–300M parameters with int8 weights (about 100–300 MB), CPU only, no GPU and no Python needed at inference. |

### Non-goals

- **Inferring values that are not written in the text** (computed totals, summaries, sentiment as prose). Fields like these must be either a classification over an enum or derived by the caller's own code from extracted fields. This limit is what buys G1.
- **Chat, instructions or prompts.** The schema's `description` strings are the only steering the model gets.
- **Matching frontier LLMs on hard inference-heavy extraction.** The research bet is to match or beat models of the same size on extractive fields while giving guarantees that no generative model can give.

---

## 2. Why bytes, and why not take Byte Latent Transformer off the shelf

Byte Latent Transformer (BLT, Meta FAIR, arXiv 2412.09871) showed that a model working directly on bytes, which groups them into patches and runs a large "latent" transformer over the patches, can match a tokenizer-based model when compute is held equal. It is also much better at character-level tasks and much more robust to noise. Those are exactly the failure modes of extraction: numbers, IDs and OCR noise. Verbex takes BLT's architecture ideas but not its weights or its generation loop:

| BLT as released | Verbex |
|---|---|
| 1B/7B weights, gated, reported as CC-BY-NC-4.0 | New weights trained by us, under a permissive license |
| Generates free-form bytes autoregressively | Points at byte spans (and picks enum options); never generates |
| Entropy-based patching: a float entropy compared to a threshold | **Deterministic rule-based patching** (§4.2). A float threshold can flip on different hardware and change every patch after it, which breaks G3. |
| Float inference in PyTorch | Integer-only Rust engine |

Learned dynamic chunking (H-Net, arXiv 2507.07955; follow-ups) is the obvious research extension. It is in scope only if the chunker itself runs in integer arithmetic, with a hysteresis margin so that near-threshold decisions are stable (§9).

---

## 3. System overview

```text
            schema (JSON Schema / Pydantic / Zod)
                         │  compile (schema.rs)
                         ▼
               FieldPlan: list of leaf queries
     e.g. "invoice.line_items[1].unit_price : Price per unit : number"
                         │
 text bytes ─► patch.rs ─► model.rs (integer forward pass) ─► per-leaf prediction
                                                    Null | Span(s,e) | Choice(k)
                         │
                         ▼
     assemble.rs: snap spans to UTF-8 boundaries, normalize (normalize.rs),
                  build nested JSON, attach byte-offset provenance
                         │
                         ▼
     canonical.rs: canonical JSON bytes + SHA-256  ──► Extraction
```

`Predictor` is a trait, so assembly, normalization and canonicalization are tested apart from the neural network. Training labels go through the same code, so evaluation always measures the shipped behaviour.

---

## 4. Model

### 4.1 Inputs

- **Document:** the raw UTF-8 bytes, with no tokenizer and no Unicode normalization. Text is not altered, so byte offsets stay true to the input.
- **Leaf queries:** each leaf of the compiled schema becomes a byte string of the form `path : description : kind`. Array slots carry their index in the path, `items[0]`, `items[1]` and so on, and slot *i* is trained to mean "the *i*-th matching record, in document order."
- **Choice candidates** (for enums and booleans): each option's text, for example `"paid"` or `"true"`. They are encoded by the same byte encoder, so enums can be defined at inference time.

### 4.2 Deterministic patching (`patch.rs`, mirrored in `training/verbex_train/patching.py`)

Each byte belongs to one class: `space` (`\t \n \v \f \r` and space), `word` (ASCII letters and digits, plus every byte ≥ 0x80 so that UTF-8 sequences stay inside words), or `punct` (everything else). A new patch starts at byte *i* when:

1. *i* = 0, or
2. the current patch already has `P_MAX` bytes (default 8), or
3. byte *i* is `punct`, or
4. byte *i* is `word` and byte *i−1* is not `word`.

Trailing spaces therefore attach to the patch before them, each punctuation byte starts a new patch, and long words are split every 8 bytes. On English text this gives about 4–5 bytes per patch, close to BPE and to BLT/H-Net compression. The Rust and Python implementations are tested against shared vectors (`tests/vectors/patching.json`).

### 4.3 Architecture (v0 target configuration)

| Component | What it does | v0 size |
|---|---|---|
| Byte embedding | `E_byte[b] + Σ_{n=3..5} E_hash_n[FNV1a32(b_{i-n+1..i}) mod B]`, the hashed n-gram embeddings from BLT | d_local=128, B=65,536 per n |
| Local encoder | Transformer over bytes with **windowed** bidirectional attention (±W bytes), so cost grows linearly with document length. As in BLT, it is narrow (`d_local`), because it runs on every byte. | 2 layers, d_local=128, 4 heads, W=64 |
| Patch pooling | Mean of the byte states in each patch (rounding integer division), projected from d_local to d | — |
| Global encoder | Full bidirectional self-attention over patches | 12 layers, d=512, 8 heads |
| Byte refine | `byte' = byte + Proj_{d→d_local}(patch_state[patch_of(byte)])` | — |
| Field encoder | Query bytes go through the shared local encoder and are mean-pooled into one field vector. Then `L_f` cross-attention layers run, where the field attends to the patch states. | 4 layers |
| Span head | `start_i = ⟨W_s f, byte'_i⟩`, `end_i = ⟨W_e f, byte'_i⟩` (W_s, W_e: d→d_local); the best (s, e) is chosen with s ≤ e < s + L_max | L_max = 256 |
| Choice head | `score_k = ⟨W_c f, c_k⟩/√d + max_i ⟨G_c c_k + G_f f, byte'_i⟩/√d_local`, with `c_k = pool(candidate_k)`. The second term **grounds** the choice: it is high only if something in the text matches the candidate, the choice counterpart of pointing at a span. | — |
| Null heads | `null = ⟨w_n, f⟩ + b_n` for spans; a separate `null_c` for choices. Span and choice logits live on very different scales, so one shared null head could not serve both (see §11). | — |

About 50M parameters in the global and field transformers, plus about 25M in the hash-embedding tables (int8, about 75 MB on disk). The hash tables can be shrunk or pruned for edge targets.

**Cross-attention keys and values are field-independent.** They are computed once per document (`DocState::field_kv`), not once per field.

### 4.5 Performance (random base-config weights; 16-thread x86-64, AVX2; engine v0.2)

| Document | Fields | Time |
|---|---|---|
| 1 KB | 10 | ≈0.2–0.3 s |
| 4 KB | 10 | ≈1.1–1.3 s (≈6 s single-threaded) |
| 4 KB | 50 | ≈1.7 s |
| 8 KB | 10 | ≈3.4 s |

Over 90% of the time goes to the 12-layer global transformer over about 1,500 patches. That's about 80 G integer ops, at about 15 GOPS per core. Before the d_local and kernel work, the 4 KB case took 23 s. Parallelism covers matrix rows, attention rows and fields; SIMD is chosen at runtime (AVX2 on x86, NEON baseline on ARM). None of this changes outputs: integer sums are order-independent, and `thread_count_does_not_change_output` and the golden digests check it. Next steps: VNNI/dot-product kernels, and a smaller `n_global` for edge configs.

**Fields are independent.** Fields do not attend to each other, so adding, removing or reordering fields in a schema never changes the value of any other field. That property is useful in its own right for plug-and-play use, and it is tested.

### 4.4 Decoding rules (all integer; ties broken toward the smallest index)

- **Span:** maximize `start_s + end_e` over s ≤ e < s + L_max. Ties go to the smallest e, then the smallest s. A monotonic-deque scan makes this O(n) per field. Word-edge rule (E16): a span may not start or end inside a run of ASCII letters or a run of ASCII digits. A letter–digit switch and any non-ASCII byte count as edges, so scripts written without spaces are unaffected.
- **Choice:** maximize `score_k`. Ties go to the smallest k.
- **Abstain:** the result is null if `null_logit + margin ≥ best_logit`. The margin is calibrated per kind (string, number, date, choice) on held-out data, to a target precision, and stored in the model file.
- **Array slot:** present if any leaf in the slot is non-null. Present slots are emitted in slot order.

---

## 5. Integer-only inference (G3)

The engine (`qmath.rs`, `model.rs`) contains no floating-point arithmetic. This is enforced with `#![deny(clippy::float_arithmetic)]` on those modules. The exporter (Python) does all the float work once: it computes scales, multipliers and lookup tables and bakes them into the model file.

| Operation | Integer definition |
|---|---|
| Linear | int8 weights (symmetric, per output channel), int8 activations (static per-tensor scale), i32 accumulation, i32 bias. Requantization: `y = clamp(rshift_round(acc · M_c, S_c), −127, 127)` with i64 intermediates. |
| `rshift_round(x, s)` | Rounds half away from zero: `x ≥ 0 ? (x + 2^{s−1}) >> s : −((−x + 2^{s−1}) >> s)`. |
| RMSNorm | `ss = Σ x²` (i64); `r = isqrt(ss · 2^16 / d)` (exact integer square root); `y_i = rshift_round(x_i · G_i · ⌊2^30 / r⌋, S)`. The input scale cancels, so one static output scale is enough. |
| Softmax | Requantize the scores into a fixed-point logit domain, subtract the maximum, clamp to [−255, 0], read `exp` from a 256-entry u32 lookup table (stored in the model), then `p_j = ⌊e_j · 2^15 / Σe⌋`. |
| GELU | 256-entry int8 → int8 lookup table, one per FFN (stored in the model). |
| Residual add | Each operand is requantized to the output scale (`M_a, S_a`, `M_b, S_b`), then the two are added and clamped. |

Because each of these is a pure function of integers, the engine can be implemented in any language and with any SIMD and still give identical bytes. The research claim, cross-platform bit-exactness, is checked by `tests/determinism.rs`, which runs a fixed random model on a fixed corpus and compares output hashes. The CI matrix runs it on linux-x86_64, windows-x86_64, macos-arm64, linux-aarch64 and wasm32-wasip1.

Precedent: I-BERT (Kim et al., 2021) showed that integer-only BERT inference costs little accuracy, and integer-only LLM engines (arXiv 2611.13730, 2603.24904) have shown matching hashes across ARM and x86. As far as we know, Verbex would be the first system to combine this with tokenizer-free input and a pointer-only output space.

---

## 6. Output assembly

1. **UTF-8 snapping:** a span that starts or ends inside a multi-byte character is widened to the nearest character boundaries. A span that is still invalid UTF-8 becomes null, with a warning.
   **Token-cut guard** (`number`, `integer`, date): a span that starts or ends inside a run of ASCII letters or digits becomes null, with a warning. For example, `7.99` taken from `9707.99` can't be a faithful reading. This turned the toy model's remaining number errors into abstentions. Plain strings may legitimately be substrings, so they are exempt.
2. **Normalization** (`normalize.rs`) is fixed code, never the model:
   - `number` / `integer`: currency symbols, spaces and thousands separators are stripped. Only a short marker of up to 4 characters with no spaces (`$`, `EUR`, `kg`, `%`) may surround the number. A span with real text around a number is rejected, so a sloppy span cannot pass as a clean value. The decimal separator is decided by fixed rules, or set per field with `x-verbex-decimal`. The number is emitted as an **exact decimal JSON number token**, never routed through a float.
   - `string` with `format: date`: the value goes to ISO 8601 `YYYY-MM-DD` using a fixed set of patterns. Day-first or month-first is a per-field option (`x-verbex-dayfirst`) and defaults to month-first.
   - Anything that cannot be parsed becomes null, plus a warning. The raw span is kept in `provenance`.
3. **Provenance:** for every non-null leaf, `{ "start": byte, "end": byte, "text": "..." }`.
4. **Canonical serialization:** keys are sorted by UTF-16 code units (RFC 8785/JCS), with no insignificant whitespace. Numbers are emitted as exact decimals from the source; this is the one documented difference from JCS. `output_hash = SHA-256(canonical(data))`. A separate `run_id = SHA-256(model_hash ‖ engine_version ‖ canonical(schema) ‖ text)` can key a result cache, which gives the strongest practical form of "one output per input" even across engine upgrades.

---

## 7. Supported schema subset (`schema.rs`)

Supported:
- `type`: object, string, number, integer, boolean, array, and `["T","null"]`
- `properties`, `items`, `enum`, `format: date`, `description`, `title`
- `anyOf`/`oneOf` containing one non-null type plus `null` (the shape Pydantic emits for `Optional`)
- local `$ref` into `$defs` or `definitions`
- `x-verbex-max-items` or `maxItems` (number of array slots; default 8, maximum 64), `x-verbex-decimal`, `x-verbex-dayfirst`
- `additionalProperties: true/false`, and annotations (`default`, `examples`, `$schema`, `$id`, `$comment`, `readOnly`, `writeOnly`, `deprecated`)

Enforced exactly after normalization (`schema::Constraints`):
- `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum` (both the draft 2020-12 numeric form and the draft-4 boolean form) on numbers and integers. Comparison is exact decimal comparison on the normalized string, with no float, so `1000.00` against `maximum: 1000` is decided exactly.
- `minLength` and `maxLength` on strings (and dates, after ISO normalization), counted in Unicode characters.
- `pattern` on strings and dates, matched against the normalized value. It is an unanchored search, as in JSON Schema; anchor with `^…$`. The regex dialect is Rust `regex`, which is linear-time and has no backtracking, so it is deterministic and safe against hostile schemas. A compiled-size cap of 1 MiB applies. Look-around and back-references are not in that dialect, so a pattern using them is a compile-time error, not a silently ignored constraint. One difference from ECMA-262: `\d`, `\w` and `\s` are Unicode-aware, so `\d` also matches non-ASCII digits. Use `[0-9]` for ASCII-only.

A violating value becomes null, with a warning naming the keyword.

Accepted but not enforced, each with a compile-time warning: `multipleOf`, `minItems`, `uniqueItems`.

`required` never fills a value in: every field can be null (G4). A required field that comes out null is reported in `warnings`, and its output path is listed in the result's `missing_required` array (in schema order; empty means complete). An absent array slot reports nothing. Pipelines route on `missing_required`; `verbex extract --strict` exits with code 3 when it is non-empty.

Rejected loudly: everything else, including `not`, `const`, `patternProperties`, `additionalProperties: {schema}`, recursive `$ref`, tuples and `allOf`. Plug-and-play means failing at compile time, not silently giving a different meaning.

Nesting depth is limited to 4. Arrays of arrays are rejected in v0.

---

## 8. Training plan (`training/`)

1. **Byte pretraining** (`pretrain.py`, implemented). The document encoder that extraction uses (byte and hashed n-gram embeddings, local encoder, deterministic patching, global transformer, byte refinement) is trained as a masked-span denoiser over raw bytes.
   - About 15% of bytes, in spans of mean length 6, are replaced with `0xFF`, a byte that never occurs in valid UTF-8. The patcher classes it as a word byte, so a masked span becomes ordinary word-like patches.
   - A linear head on the refined byte states predicts the original bytes, and is discarded afterwards. Extraction training starts from the encoder with `train.py --init`.
   - Training is batched and padded on the GPU. The n-gram hashing is vectorized in numpy and tested to be bit-identical to the engine's.
   - Current corpus: one FineWeb-Edu shard (`sample/10BT/000_00000.parquet`, 726k documents, ODC-By license). Its last row group is held out for evaluation.
   - Planned additions: synthetic OCR-noise variants, and forms, receipts and tables rendered to text.
2. **Extraction data by distillation.**
   - **Teacher labeling** (`teacher.py`, implemented): Claude labels about 50–200k documents across varied schemas. For each leaf of the engine's compiled plan it returns a verbatim quote plus a unique evidence quote, using structured outputs, so the response is always parseable JSON. Server-side refusal fallback is on. The script resumes from the last labeled input line.
   - Each label is aligned to a byte span with `align.py`. Exact match comes first, and the evidence quote is used to break ties between multiple occurrences. A label that cannot be aligned, or a typed quote the engine cannot normalize, becomes `{"ignore": true}`. That leaf is excluded from the loss, neither fuzz-matched nor turned into null. The model never learns to point at text that isn't there, and never learns to abstain on a value that may be present.
   - Include public sets: CORD, SROIE, FUNSD (converted), and CrossNER / Pile-NER as schemas over entity lists.
   - **At least 30% of leaves are null on purpose.** Schemas are augmented with fields that are absent from the document. This is the PhantomFill fix: abstention is trained in, not prompted.
   - Augment with schema paraphrases (renamed keys, rewritten descriptions, shuffled field order) and byte-level OCR noise.
2b. **Synthetic multi-domain data** (`synth.py`, implemented): a procedural generator for controlled experiments before teacher data exists.
   - Five domains: invoice, contact, event, shipment, and job (held out).
   - Schema-key synonyms, varied date and number formats, form, prose and compact layouts.
   - About 25% of fields are absent and labeled null.
   - Same-kind distractors, such as "Subtotal" next to "Total".
   - Arrays, enums and booleans.
   
   Spans are recorded while the text is built, so they are exact by construction. A test checks that every label normalizes cleanly in the engine.
3. **Quantization-aware training.** Fake-quant int8 runs in the PyTorch model, and the training-time patching is the exact patching used at inference.
4. **Export** (`export.py`) computes the scales, multipliers and lookup tables and writes the `.vbx` file.
5. **Calibration** (`calibrate.py`). The null margins are tuned per kind on held-out data using the **integer engine** through the Python binding, not the float model. `Extractor::leaf_scores` reports each leaf's best candidate, its raw lead over null, and the exact value the engine would emit. For each kind, calibration picks the lowest integer margin whose emitted values reach the target precision, and writes it into the `.vbx`.
   - "Correct" is judged on the normalized emitted value, so `$12.50` and `12.50` agree.
   - Candidates the engine's own guards would null are excluded, because they are never emitted.

---

## 9. Evaluation (what the paper would report)

| Metric | Definition |
|---|---|
| Field F1 (exact after normalization) | Standard metric, by field kind |
| **Fabrication rate** | Non-null predictions on fields that are absent from the document. Verbex can still be wrong here, by pointing at the wrong span, but it cannot produce text that is not in the document. Report both. |
| **Ungrounded value rate** | Fraction of values that are not substrings of the input. 0 by construction for Verbex; measured for the baselines. |
| **Cross-platform hash agreement** | % of (doc, schema) pairs with identical `output_hash` across 5 platforms. The claim is 100%. |
| Robustness | Drop in F1 under OCR noise (Tesseract-style corruption, as in arXiv 2609.17538) |
| Cost | Parameters, MB on disk, ms/doc on a 4-core x86 machine and on a Raspberry Pi 5 |

**Benchmarks:** ExtractBench (LlamaIndex variant), CORD and SROIE (clean and OCR-noised), CrossNER (zero-shot), and a PhantomFill-style absent-field suite.
**Baselines:** GLiNER2 (205M), NuExtract-2.0-2B with grammar-constrained decoding, ByT5-small span-extraction fine-tune, and a token-level Verbex ablation of the same size.

**Research questions:**
1. At ≤ 300M parameters, does byte-level input beat BPE input on extractive fields, especially numbers, IDs and noisy text?
2. What accuracy does integer-only inference cost compared with the float model?
3. Does deterministic patching lose accuracy compared with entropy or learned patching?
4. How far does a pointer-only extractor fall behind generative 2B–4B extractors on all fields, and on extractive fields alone?

---

## 10. Known limitations and roadmap

- **Long documents** (implemented in v0.2, `window.rs`):
  - Inputs longer than `max_doc_bytes` (8 KiB in base) are split into windows whose boundaries are patch starts of the full document. The overlap is `2·max_span`, so any emittable span fits inside a window.
  - **Scalar leaves** take the window with the largest `best − (null + margin)`, with ties going to the earliest window.
  - **Arrays** concatenate the items from all windows in document order, drop exact duplicates from the overlaps, and truncate to `max_items`.
  - Documents that fit in one window take the unchanged single-window path. A second golden digest covers the windowed path on every platform.
  - The hard ceiling is 64 MiB.
  - Known limit: items consisting only of choices that are identical across windows are merged.
- **Values that need inference** are out of scope by design (see the non-goals).
- **Tables and layout:** the input is text only. Use Docling, Marker or similar upstream to turn PDFs into text first. Layout tokens are a possible extension.
- **Training compute and data licensing:** these are open questions for the project, not for the engine.

---

## 11. Experiment log

All runs: `small` config (about 2.8M parameters including hash tables), 3,000 steps × 8 documents, QAT from step 2,100, trained on `synth.py` domains invoice, contact, event and shipment. Evaluation runs on the **integer engine** with 400 held-out documents in-domain and 400 from the never-seen `job` domain. Metrics are those defined in §9.

**E1: shared null head, ungrounded choices (engine 0.2.0).** Float/integer decision agreement was 0.966. Ungrounded rate 0.0, and outputs were thread-invariant.

| Data | P | R | F1 | Fabrication | Span F1 (date / int / number / string) | Choice F1 (enum / bool) |
|---|---|---|---|---|---|---|
| In-domain | 0.87 | 0.80 | 0.83 | 6.2% | 0.996 / 0.93 / 0.90 / 0.89 | **0.00 / 0.49** |
| Held-out `job` | 0.80 | 0.45 | 0.58 | 10.7% | 0.99 / 0.25 / 0.05 / 0.79 | 0.00 / 0.21 |

Diagnosis: span extraction learns well, but the choice head stayed at chance (choice cross-entropy 1.34). Float and integer agreed, so the integer conversion was not at fault. On an isolated task the choice head could learn, but its unscaled dot-product logits reached about 25 and the loss spiked. In the mixed-task run it never converged. Booleans fabricated 95% of the time on absent fields.

Fix (E2): scale choice logits by 1/√d, give choices their own null head, and add the grounding term above. In a 600-step probe, choice cross-entropy then fell steadily, from 1.76 to 0.90, where E1 was still at 1.34 after 3,000 steps.

**E2: grounded choices plus a separate choice null head (engine 0.2.0, current).** Float/integer decision agreement was 0.974. Ungrounded rate 0.0, and outputs were thread-invariant.

| Data | P | R | F1 | Fabrication | Span F1 (date / int / number / string) | Choice F1 (enum / bool) |
|---|---|---|---|---|---|---|
| In-domain | 0.93 | 0.87 | **0.90** | **0.45%** | 0.998 / 0.93 / 0.90 / 0.90 | 0.56 / **1.00** |
| Held-out `job` | 0.81 | 0.41 | 0.54 | 7.1% | 0.998 / 0.11 / 0.07 / 0.75 | 0.02 / 0.03 |

Compared with E1:
- Booleans went from F1 0.49, with 95% fabrication on absent fields, to F1 1.00 with 0% fabrication.
- Overall in-domain fabrication fell 14×, from 6.2% to 0.45%.
- Enums went from never emitted to F1 0.56: precision 0.82, recall 0.42, so they are still under-recalled.
- Span fields were unchanged.

Out of domain, choices do not transfer at all yet, because the `job` enum values and boolean phrasings never appear in training.

Zero-shot transfer to `job` is good for dates and strings, which share surface forms with the training domains, and poor for numbers and integers (`salary_min`, `years_experience`). The model has learned key-specific number cues rather than schema semantics. Schema-description diversity and teacher data are the expected remedies, and they are the next research step.

**E3: invented-schema curriculum (`--random-frac 0.5`).** Half of the training documents use schemas invented on the fly (`synth.make_random_example`). Field names come from a 338-word vocabulary, the text label is derived from the field name, and enum options and yes/no booleans are random. **Every content word of the held-out `job` domain is excluded from that vocabulary**, so any transfer must come from a learned skill of matching schema words to document labels, not from memorized words. Same budget as E2 (3,000 steps).

| Run | Split | P | R | F1 | Fabrication | F1 by kind (date / int / number / string / enum / bool) |
|---|---|---|---|---|---|---|
| E2 | in-domain | 0.93 | 0.87 | 0.90 | 0.4% | 1.00 / 0.93 / 0.90 / 0.90 / 0.56 / 1.00 |
| E2 | held-out `job` | 0.81 | 0.41 | 0.54 | 7.1% | 1.00 / 0.11 / 0.07 / 0.75 / 0.02 / 0.03 |
| E3 | in-domain | 0.84 | 0.78 | 0.81 | 6.8% | 0.84 / 0.75 / 0.70 / 0.84 / 0.82 / 0.87 |
| E3 | held-out `job` | 0.87 | 0.58 | **0.70** | 7.4% | 0.99 / 0.60 / 0.64 / 0.85 / 0.22 / 0.38 |

Zero-shot F1 on `job` rose from 0.54 to 0.70: integers 0.11 → 0.60, numbers 0.07 → 0.64. This supports the hypothesis that schema diversity, not domain count, drives transfer. In-domain F1 fell from 0.90 to 0.81, but the run was under-trained: final training loss was 0.98, against 0.05 for E2, with half the fixed-domain data.

Float/integer agreement was 0.937, so the run **failed the 0.95 export check**. That is expected for a model that has not converged: many decisions sit close to a threshold, where quantization can flip them. E4 trains the same mix for longer.

**E4: same mix as E3, trained longer (8,000 steps, QAT from step 6,000).** Float/integer agreement was 0.976, so the run passed the export check.

| Run | Split | P | R | F1 | Fabrication | F1 by kind (date / int / number / string / enum / bool) |
|---|---|---|---|---|---|---|
| E4 | in-domain | 0.91 | 0.89 | **0.90** | 1.4% | 0.99 / 0.92 / 0.90 / 0.89 / 0.73 / 1.00 |
| E4 | held-out `job` | 0.78 | 0.71 | **0.74** | 15.8% | 1.00 / 0.85 / 0.75 / 0.76 / 0.39 / 0.66 |

With enough training, the invented-schema curriculum costs nothing in-domain (F1 0.90, matching E2, and enums improve from 0.56 to 0.73). Zero-shot F1 rises to 0.74, against 0.54 for E2: integers 0.11 → 0.85, numbers 0.07 → 0.75. The new weakness is out-of-domain fabrication (15.8%). The model answers more readily on unfamiliar schemas.

**E4 + calibration.** Margins are calibrated on 600 *invented-schema* documents (never on `job`) and then evaluated on the same held-out sets.

| Margins | Job F1 | Job fabrication | In-domain F1 | In-domain fabrication |
|---|---|---|---|---|
| 0 (uncalibrated) | 0.74 | 15.8% | 0.90 | 1.4% |
| Precision target 0.95 | 0.37 | **3.0%** | 0.87 | **0.0%** |

Calibration learned on invented schemas transfers as abstention control: out-of-domain fabrication falls about 5×, and in-domain fabrication falls to zero. Out-of-domain recall falls from 0.71 to 0.23, so on unfamiliar schemas the model's confidence is genuinely lower. The precision target is the deployment dial between "never guess" and "answer more". Closing the gap (high recall *and* low fabrication out of domain) is the job of byte-level pretraining and teacher-labelled real data.

**E5: byte-level pretraining.** The small encoder is pretrained for 20,000 steps of masked-span denoising (§8.1) on one FineWeb-Edu shard (726k documents; last row group held out), reaching held-out masked-byte accuracy 0.277. E5 then runs the E4 recipe exactly (synth, random-frac 0.5, 8,000 steps, QAT from step 6,000, lr 2e-3) starting from that checkpoint. E4g is the same recipe from scratch on the same GPU, so the only difference between E4g and E5 is the initialization. Float/integer agreement: E4g 0.974, E5 0.969 (both pass). No calibration (margins 0).

| Run | Split | P | R | F1 | Fabrication | F1 by kind (date / int / number / string / enum / bool) |
|---|---|---|---|---|---|---|
| E4g (scratch) | in-domain | 0.92 | 0.89 | **0.90** | 1.6% | 0.99 / 0.90 / 0.89 / 0.89 / 0.75 / 1.00 |
| E4g (scratch) | held-out `job` | 0.78 | 0.70 | **0.74** | 15.6% | 1.00 / 0.89 / 0.76 / 0.78 / 0.27 / 0.66 |
| E5 (pretrained) | in-domain | 0.93 | 0.90 | **0.92** | 1.0% | 0.99 / 0.92 / 0.90 / 0.91 / 0.79 / 0.99 |
| E5 (pretrained) | held-out `job` | 0.90 | 0.67 | **0.77** | **4.6%** | 0.99 / 0.83 / 0.68 / 0.82 / 0.61 / 0.45 |

E4g reproduces E4 (job F1 0.74, fabrication 15.6% vs 15.8%), so the GPU rerun is a fair baseline. Pretraining's main effect is on out-of-domain abstention: fabrication on the unseen `job` schema falls from 15.6% to 4.6% (3.4×) with no calibration at all, while job F1 rises from 0.74 to 0.77 (precision 0.78 → 0.90, recall 0.70 → 0.67). Uncalibrated E5 is close to calibrated E4 on fabrication (4.6% vs 3.0%) at twice the F1 (0.77 vs 0.37). Enums improve both in-domain (0.75 → 0.79) and out of domain (0.27 → 0.61); booleans and numbers out of domain get worse (0.66 → 0.45, 0.76 → 0.68). Caveats: one seed per arm, one shard of pretraining text, and the fine-tuning recipe was tuned for scratch training.

**E5 + calibration** (`training/scripts/calibrate_runs.py`). Both models are calibrated as E4 was: margins are fitted on 600 invented-schema documents, never on `job`. The "×s" rows multiply the precision-0.95 margins by s, which sweeps the dial between the uncalibrated and fully calibrated models.

| Margins | E4g job F1 | E4g job fabrication | E5 job F1 | E5 job fabrication | E4g / E5 in-domain F1 |
|---|---|---|---|---|---|
| 0 (uncalibrated) | 0.74 | 15.6% | **0.77** | 4.6% | 0.90 / 0.92 |
| 0.95 target ×0.1 | 0.74 | 9.4% | **0.75** | **2.8%** | 0.90 / 0.92 |
| 0.95 target ×0.25 | 0.71 | 6.2% | **0.71** | **1.9%** | 0.90 / 0.92 |
| 0.95 target ×0.5 | 0.58 | 4.5% | **0.62** | **0.9%** | 0.90 / 0.92 |
| Precision target 0.95 (0.98 is identical) | 0.39 | 0.9% | **0.43** | **0.4%** | 0.87 / 0.91 |

At every margin setting, the pretrained model is at least as good on job F1 and fabricates 2–5× less. For a fixed fabrication budget the gap is large: at about 4.5% job fabrication, E4g needs half-strength margins and reaches F1 0.58, while uncalibrated E5 reaches 0.77. E5's calibrated margins are also about half the size of E4g's (e.g. string 57 vs 113), so its null decisions are better separated. In-domain, E5 at full calibration keeps F1 0.91 with zero fabrication, against E4g's 0.87.

The full precision target still costs too much recall on unfamiliar schemas (0.27). Invented schemas are harder than a real schema such as `job`, so margins fitted on them are too strict there. A deployment that knows its schema should calibrate on a small labelled sample of that schema; the ×0.1 setting is a reasonable zero-shot default.

**Seed replication (seed 1, same recipe; `calibrate_runs.py` on the same fixed sets).** Float/integer agreement: E4g-s1 0.979, E5-s1 0.970.

| Margins | E4g s0 / s1 job F1 | E4g s0 / s1 job fab. | E5 s0 / s1 job F1 | E5 s0 / s1 job fab. |
|---|---|---|---|---|
| 0 (uncalibrated) | 0.74 / 0.75 | 15.6% / 11.5% | 0.77 / 0.78 | 4.6% / 10.1% |
| 0.95 target ×0.1 | 0.74 / 0.73 | 9.4% / 7.9% | 0.75 / 0.77 | 2.8% / 7.0% |
| 0.95 target ×0.25 | 0.71 / 0.68 | 6.2% / 6.1% | 0.71 / 0.73 | 1.9% / 4.6% |
| 0.95 target ×0.5 | 0.58 / 0.53 | 4.5% / 3.3% | 0.62 / 0.68 | 0.9% / 2.7% |
| Precision target 0.95 | 0.39 / 0.27 | 0.9% / 0.7% | 0.43 / 0.56 | 0.4% / 1.5% |

The seed-0 fabrication gap was partly luck. Uncalibrated, E5-s1 fabricates 10.1% against E4g-s1's 11.5%, so the averaged reduction is about 1.8× (13.6% → 7.4%), not 3.4×, and seed variance in fabrication is large (±3–5 points). What replicates is the F1/abstention trade-off. Pretrained models have higher job F1 at every setting in both seeds, and the advantage grows as margins tighten: at full calibration, job F1 is 0.43/0.56 for the pretrained models against 0.39/0.27 for the scratch models. At matched fabrication of about 4.5%, E5 reaches 0.77/0.73 against 0.58/~0.6 for E4g. Conclusion: pretraining consistently improves zero-shot recall at a given abstention level, but fabrication alone needs more seeds to measure.

**E6: scaling the encoder (medium config, 12.2M parameters, about 4.5× small).** Pretraining uses the same corpus and recipe (20,000 steps), and held-out masked-byte accuracy rises from 0.277 (small) to **0.299**. The bigger model learns more from the same text, and its curve is still rising slowly at the end. E6 (pretrained) and E6g (scratch) then run the E5 fine-tuning recipe unchanged, one seed each. Float/integer agreement: E6 0.970, E6g 0.972.

| Margins | E6g job F1 / fab. | E6 job F1 / fab. | E6g / E6 in-domain F1 |
|---|---|---|---|
| 0 (uncalibrated) | 0.70 / 13.4% | **0.76** / 10.0% | 0.93 / 0.94 |
| 0.95 target ×0.1 | 0.69 / 10.6% | **0.75** / 8.3% | 0.93 / 0.94 |
| 0.95 target ×0.25 | 0.65 / 5.9% | **0.71** / 7.7% | 0.93 / 0.94 |
| 0.95 target ×0.5 | 0.54 / 2.2% | **0.62** / 5.2% | 0.92 / 0.94 |
| Precision target 0.95 | 0.36 / 0.3% | **0.46** / 2.2% | 0.90 / 0.92 |

1. **Scale helps in-domain:** F1 0.93–0.94, against 0.90–0.92 for small, and pretrained E6 holds 0.92 with zero fabrication at full calibration.
2. **Scale alone does not help zero-shot:** scratch job F1 *drops* from 0.74–0.75 (small) to 0.70 (medium), so the bigger model fits the training domains more closely.
3. **Pretraining keeps out-of-domain F1 up at either size:** E6 reaches 0.76 against E6g's 0.70, and it is ahead at every margin scale. But at matched fabrication the two medium models are close. For example, E6g ×0.25 gives F1 0.65 at 5.9%, and E6 ×0.5 gives 0.62 at 5.2%. Unlike small seed 0, E6's margins fitted on invented schemas are larger than E6g's.

**Reading across E4–E6:** pretraining reliably improves zero-shot recall and F1. Its effect on the fabrication/recall frontier is within seed noise at both sizes. The out-of-domain ceiling now looks set by the fine-tuning data (one synthetic generator plus invented schemas), not by encoder capacity or pretraining. The next lever is data: teacher-labelled real documents (§8.2), which also give a calibration set that looks like deployment. More seeds per arm would tighten the frontier comparison.

**E7: human-annotated real data** (`realdata.py`). Two public datasets are converted, using only human labels. Every span label must equal the annotated value byte for byte; anything that cannot be located that way is an ignore label.
- **SQuAD 2.0** (CC BY-SA 4.0): each paragraph is a document, its questions are field descriptions, and the adversarial unanswerable questions become null labels. That gives 25.9k training documents, 82.6k spans and 43.5k nulls.
- **MultiWOZ 2.2** (CC BY 4.0): the dialogue up to a user turn is the document, and the annotated dialogue state gives the labels. Categorical slots become enum choices with canonical values, and free-text slots become their annotated span. That gives 21.3k training documents, 35k spans, 81k choices and 128k nulls.

*Zero-shot baseline* (synth-only models on 400 SQuAD-dev / MultiWOZ-test documents):

| Model | SQuAD F1 | SQuAD fab. | MultiWOZ F1 | MultiWOZ fab. |
|---|---|---|---|---|
| E4g (small, scratch) | 0.00 | 0.6% | 0.10 | 46% |
| E5 (small, pretrained) | 0.00 | 1.6% | 0.09 | 65% |
| E6 (medium, pretrained) | 0.00 | 3.5% | 0.08 | 52% |

The synthetic curriculum does not transfer to real text at all: dialogue state fabricates on half of the absent slots.

*E7 / E7g:* the E5 recipe (small, 8,000 steps), with half the training documents drawn from SQuAD + MultiWOZ (equal odds) and half from synth.

| Run | Synth in-domain F1 / fab. | Job F1 / fab. | SQuAD F1 / fab. | MultiWOZ F1 / fab. | Float/int agreement |
|---|---|---|---|---|---|
| E7g (scratch) | 0.79 / 6.7% | 0.68 / 13.5% | 0.03 / 3.7% | **0.55** / 12.3% | 0.938 (fails 0.95) |
| E7 (pretrained) | 0.84 / 6.1% | 0.62 / 20.7% | 0.03 / 4.1% | 0.49 / 12.9% | 0.943 (fails 0.95) |

1. **MultiWOZ is learnable:** F1 rises from 0.09 to 0.49–0.55, and fabrication falls from about 50% to 12%.
2. **SQuAD is not learned at this scale:** recall is 0.02, so the model almost always abstains. SQuAD questions need reasoning over the passage ("what did X do after Y?"). Our span head scores bytes against a *single field vector* over a *field-independent* document encoding (the caching design of §4.3). That is a late-interaction reader, the weakest family on SQuAD, and here it is also 2.7M parameters. Schema extraction ("price range", "arrival time") fits this design; open-question QA does not.
3. **The mix costs synthetic accuracy** (in-domain 0.92 → 0.84), and both runs fail the export agreement check. With half the steps going to real data and a quarter to an unlearned task, the model is under-trained, as in E3.

Next: drop SQuAD as training data (keep its unanswerable questions as an abstention probe), train on MultiWOZ + synth for longer, and use the medium config.

**E8 / E8g: MultiWOZ + synth, medium.** The E6 recipe (medium, 16,000 steps, half the synthetic documents over invented schemas), with 40% of training documents drawn from MultiWOZ. E8 starts from the medium pretrained checkpoint and E8g from scratch. Both runs were interrupted once and continued from `--resume` checkpoints, so they are not bit-reproducible from a single command. One seed each.

| Run | Synth in-domain F1 / fab. | Job F1 / fab. | Job enum F1 | SQuAD F1 / fab. | MultiWOZ F1 / fab. | Float/int agreement |
|---|---|---|---|---|---|---|
| E6 (synth only, pretrained) | 0.94 / 2.0% | **0.76** / 10.0% | **0.56** | 0.00 / 3.5% | 0.08 / 52% | pass |
| E8g (scratch) | 0.94 / 0.8% | 0.68 / 15.2% | 0.04 | 0.00 / 0.6% | 0.78 / 8.0% | 0.978 |
| E8 (pretrained) | 0.94 / **0.5%** | 0.72 / **6.2%** | 0.01 | 0.00 / 3.6% | **0.88** / 6.3% | 0.976 |

1. **Real-data extraction works when the model is big enough and trained long enough.** MultiWOZ F1 rises from 0.08 (E6) to 0.88, with fabrication at 6%. Unlike E7, synthetic in-domain accuracy is not lost (0.94), and both exports pass the agreement check.
2. **Pretraining helps clearly here:** on MultiWOZ, E8 reaches 0.88 against E8g's 0.78. On the held-out job domain, its fabrication is 6.2% against 15.2%. This is the largest pretraining effect so far, but it is one seed per arm.
3. **Regression: enum fields on unseen schemas collapse.** On job enums, recall is 0.004 against E6's 0.39. The model abstains rather than fabricates (enum fabrication is 0%), so job F1 drops 0.76 → 0.72, while job fabrication improves from 10.0% to 6.2%. A likely cause: MultiWOZ contributes most of the enum examples, and 51% of its enum labels are absent (synth: 25%). They are also drawn from one small, fixed value vocabulary. The choice head therefore learns to answer familiar values and to abstain on unfamiliar ones.
4. **Calibration:** E8 at margin scale ×0.1 gives job F1 0.71 at 5.1% fabrication. E6 needed ×0.5 to reach a similar fabrication level, at F1 0.62 / 5.2%.

Next: fix the enum regression without losing MultiWOZ. Candidates are down-sampling MultiWOZ's absent categorical slots toward the synthetic null rate, capping enum leaves per MultiWOZ document, and raising the share of invented-schema enums.

**E9: rebalanced MultiWOZ nulls, medium, pretrained.** The E8 recipe, but the MultiWOZ training set was regenerated with `realdata.py --null-enum-keep 0.33`. Absent categorical slots are dropped from the schema two times out of three, so 25% of MultiWOZ enum labels are null (matching synth) instead of 51%. One seed, run straight through.

| Run | Synth in-domain F1 / fab. | Job F1 / fab. | Job enum P / R / F1 / fab. | MultiWOZ F1 / fab. | Float/int agreement |
|---|---|---|---|---|---|
| E6 | 0.94 / 2.0% | **0.76** / 10.0% | 0.97 / 0.39 / **0.56** / 0% | 0.08 / 52% | pass |
| E8 | 0.94 / **0.5%** | 0.72 / **6.2%** | 0.33 / 0.00 / 0.01 / 0% | **0.88** / **6.3%** | 0.976 |
| E9 | **0.95** / 2.9% | 0.72 / 11.5% | 0.51 / 0.11 / 0.18 / 11.5% | 0.80 / 16.7% | 0.982 |

1. **The null rate is only a small part of the enum problem.** Job enum F1 recovers from 0.01 to 0.18, far short of E6's 0.56, and the recovered answers are poor: enum precision is 0.51, and enum fabrication rises from 0% to 11.5%. The model has become less willing to abstain, but no better at choosing among unfamiliar options. The fixed MultiWOZ value vocabulary, not the null rate, is the more likely main cause.
2. **It costs MultiWOZ.** F1 falls from 0.88 to 0.80 and fabrication rises from 6.3% to 16.7%. The test set keeps the original 51% null rate, so a model trained to expect fewer absent slots answers more of them wrongly. Rebalancing the training prior moves the test-time abstention rate along with it.
3. **Calibration does not rescue it.** At margin scale ×0.1, job F1 is 0.71 at 10.3% fabrication (E8: 0.71 at 5.1%).

Verdict: E9 is worse than E8 overall and is not adopted. `--null-enum-keep` stays in `realdata.py` with a default of 1.0, which leaves the converter's output unchanged.

Next: attack the fixed vocabulary directly. During training, rename and shuffle MultiWOZ enum options per document, for example by mapping `"cheap"/"moderate"/"expensive"` to synonyms or arbitrary labels that still occur in the text, so the choice head has to read the options instead of memorizing them. Also raise the share of invented-schema enums in the synthetic half.

**E10: enum option augmentation, medium, pretrained.** The E8 recipe on the original MultiWOZ data, plus `train.py --enum-aug 0.75`. For each MultiWOZ enum property, with probability 0.75 per sampled document, the option list is shuffled, may be cut to a random subset (the gold value is always kept) and may gain one to three distractor words from the synthetic vocabulary. Labels are unchanged, so every answer is still grounded in the text. One seed, run straight through.

| Run | Synth in-domain F1 / fab. | Job F1 / fab. | Job enum P / R / F1 / fab. | MultiWOZ F1 / fab. | Float/int agreement |
|---|---|---|---|---|---|
| E6 | 0.94 / 2.0% | **0.76** / 10.0% | 0.97 / 0.39 / **0.56** / 0% | 0.08 / 52% | pass |
| E8 | 0.94 / 0.5% | 0.72 / 6.2% | 0.33 / 0.00 / 0.01 / 0% | **0.88** / **6.3%** | 0.976 |
| E9 | 0.95 / 2.9% | 0.72 / 11.5% | 0.51 / 0.11 / 0.18 / 11.5% | 0.80 / 16.7% | 0.982 |
| E10 | 0.94 / **0.2%** | 0.71 / **4.0%** | 0.88 / 0.25 / 0.38 / 2.6% | 0.85 / 7.8% | 0.978 |

1. **Memorized option sets were the main cause of the enum regression.** Job enum F1 recovers from 0.01 to 0.38, two thirds of the way back to E6, and the recovered answers are precise (0.88, against E9's 0.51). Unlike E9, the model reads the options instead of simply abstaining less.
2. **Fabrication on the unseen domain is the lowest of any run** (but see *E10 seeds* below: this was a lucky seed): 4.0%, against 6.2% for E8 and 10.0% for E6, at the same job F1 (0.71 against 0.72). In-domain fabrication is 0.2%.
3. **MultiWOZ costs a little:** F1 is 0.85 against 0.88, and fabrication 7.8% against 6.3%. That is a small price compared with E9's.
4. **Calibration:** at margin scale ×0.1, job F1 is 0.69 at 3.4% fabrication, and in-domain fabrication is 0.0%.

Verdict: E10 replaces E8 as the best recipe. It trades 0.03 of MultiWOZ F1 for working enums on new schemas and the lowest held-out fabrication so far. One seed, so the 0.38 vs 0.01 enum gap is far outside seed noise, but the 0.85 vs 0.88 MultiWOZ gap may not be.

Next: close the rest of the enum gap. Candidates are a higher `--enum-aug`, applying the same perturbation to the synthetic fixed-domain enums, and a second seed to put error bars on E8 against E10.

**E11: stronger enum augmentation, also on synthetic documents.** The E10 recipe with `--enum-aug 0.9` (up from 0.75) and `--enum-aug-synth 0.5`, which applies the same perturbation to half the enum properties of synthetic documents. It was interrupted twice and continued from `--resume` checkpoints at steps 1,500 and 5,500. One seed.

| Run | Synth in-domain F1 / fab. | Job F1 / fab. | Job enum P / R / F1 / fab. | Job boolean F1 | MultiWOZ F1 / fab. | Float/int agreement |
|---|---|---|---|---|---|---|
| E6 | 0.94 / 2.0% | **0.76** / 10.0% | 0.97 / 0.39 / **0.56** / 0% | 0.55 | 0.08 / 52% | pass |
| E10 | 0.94 / **0.2%** | 0.71 / **4.0%** | 0.88 / 0.25 / 0.38 / 2.6% | 0.49 | 0.85 / **7.8%** | 0.978 |
| E11 | 0.94 / 1.2% | 0.72 / 13.7% | 0.92 / 0.22 / 0.35 / 1.3% | **0.70** | **0.86** / 9.1% | 0.982 |

1. **More augmentation does not close the enum gap.** Job enum F1 is 0.35 against E10's 0.38, within what one seed can explain. Precision stays high (0.92). The remaining gap to E6 is recall, which augmenting the options does not address.
2. **Held-out fabrication jumps from 4.0% to 13.7%,** and it does not come from enums (1.3%). Calibration does not recover it: at ×0.1, job F1 is 0.70 at 12.0% fabrication. Boolean F1 rises from 0.49 to 0.70, so the model answers more readily across the board. Run to run, E6 → E8 → E9 → E10 → E11 job fabrication has ranged from 4% to 15% with small recipe changes. **That spread is most likely seed variance, so E10's 4.0% may itself be a lucky draw.**
3. MultiWOZ is unchanged within noise: 0.86 against 0.85.

Verdict: E11 is not adopted. `--enum-aug-synth` stays, off by default. E10 remains the reference recipe, but held-out fabrication cannot be compared reliably from one seed per arm.

Next: before more recipe changes, run E10 with two more seeds (`--seed 1`, `--seed 2`) to measure the variance of job fabrication and enum F1. Every comparison from here needs error bars.

**E10 seeds: run-to-run variance.** The E10 recipe repeated with `--seed 1` and `--seed 2`, each run straight through. A seed changes the initial order of training data and augmentation, and also which 400 documents train.py's own evaluation draws. The "common sets" columns therefore re-evaluate all three models on the same seed-0 documents (`scripts/calibrate_runs.py`, no margins), which isolates model variance.

| Seed | Job F1 / fab. (common sets) | Synth in-domain fab. (common sets) | Job enum P / R / F1 / fab. (own sets) | MultiWOZ F1 / fab. | Float/int agreement |
|---|---|---|---|---|---|
| 0 | 0.71 / 4.0% | 0.2% | 0.88 / 0.25 / 0.38 / 2.6% | 0.85 / 7.8% | 0.978 |
| 1 | 0.73 / 11.9% | 1.6% | 0.59 / 0.37 / 0.45 / 23.7% | 0.88 / 7.7% | 0.977 |
| 2 | 0.73 / 10.3% | 0.9% | 0.91 / 0.42 / 0.58 / 5.1% | 0.87 / 8.3% | 0.982 |
| **mean** | **0.72 / 8.7%** | 0.9% | – / – / **0.47** / – | **0.87 / 7.9%** | |

1. **Held-out fabrication is noisy across seeds:** 4.0–11.9% on identical test documents. Seed 0's 4.0% was a lucky draw. The E8 (6.2%), E10 (4.0%) and E11 (13.7%) fabrication differences all fall inside this spread, and so does E6's 10.0%. **Recipe changes since E6 have not been shown to move held-out fabrication.** Job F1 is stable (0.71–0.73).
2. **The enum fix is real.** Enum F1 is 0.38–0.58 (mean 0.47) against E8's 0.01, and E6's 0.56 is inside the range. Enum precision varies, though: seed 1 fabricates on 24% of absent enum fields.
3. **MultiWOZ does not pay for the enum fix.** The mean is 0.87 against E8's 0.88, so the 0.85 single-seed figure in E10 was also noise.
4. **Calibration narrows but does not remove the spread.** At precision target 0.95 with no scaling, job fabrication is 2.1 / 5.8 / 5.2% at job F1 0.38 / 0.49 / 0.44. At ×0.1 it is 3.4 / 10.7 / 8.9%.

Verdict: E10 stands as the recipe, on the strength of enums and MultiWOZ, not fabrication. From here, a recipe change counts only if it beats the seed spread above: about ±4 points of job fabrication and ±0.1 of enum F1. Held-out fabrication of roughly 9% at default margins is now the main open problem.

**Soup: averaging the three E10 seeds' weights (negative).** `scripts/average_models.py` averages the float weights of the three E10 runs uniformly, then exports the result. All three start from the same pretrained checkpoint, so the hope was that they share a loss basin, which makes weight averaging work for fine-tunes in the literature.

| Model | Synth in-domain F1 / fab. | Job F1 / fab. | Job enum F1 | MultiWOZ F1 | Float/int agreement |
|---|---|---|---|---|---|
| E10 (seed mean) | 0.94 / 0.9% | 0.72 / 8.7% | 0.47 | 0.87 | 0.977–0.982 |
| Soup of 3 | 0.67 / 19.5% | 0.60 / 14.9% | 0.00 | 0.25 | **0.897 (fails)** |

The averaged model is broken, and not only in quantization: enum and boolean heads collapse to 0, and MultiWOZ falls to 0.25. After 16,000 steps at learning rate 2e-3, the seeds have moved into different basins, so the pretrained init is too far back to hold them together. Weight averaging across independent runs is ruled out for this recipe. The script is kept, since averaging still applies to checkpoints *within* one run, which do share a basin.

Next: reduce variance inside a single run. The main candidate is an exponential moving average of the weights over the QAT phase: one model, with no inference cost. (The one-cycle schedule already anneals the learning rate to near zero, so a lower final rate is not a separate lever.)

**E12: weight EMA over the QAT phase (not adopted; mixed).** E10 seed 1 plus `--ema 0.9995`. From step 12,000, when QAT starts, train.py keeps an exponential moving average of the weights. At the end it loads the averaged weights, re-observes activation ranges on 400 documents, and exports. The run stopped twice, so it was resumed from checkpoints at steps 5,000 and 10,000. A resume restarts the synthetic data stream, so E12 is the same seed as E10 seed 1 but not an exact replay.

| Run | Job F1 / fab. (common sets) | Job enum P / R / F1 / fab. | MultiWOZ F1 / fab. | Job F1 / fab. at precision 0.95 | Float/int agreement |
|---|---|---|---|---|---|
| E10 seed 1 | 0.73 / 11.9% | 0.59 / 0.37 / 0.45 / 23.7% | 0.88 / 7.7% | 0.49 / 5.8% | 0.977 |
| E12 seed 1 | 0.70 / 6.9% | 0.96 / 0.11 / 0.19 / 1.1% | 0.86 / 8.8% | 0.48 / 3.7% | 0.974 |

1. **The EMA model is more conservative.** Job fabrication falls by 5 points, just outside the ±4-point seed spread. Recall falls with it, and job F1 drops from 0.73 to 0.70.
2. **Enums pay for it.** Enum precision rises to 0.96, but recall collapses to 0.11, so enum F1 is 0.19. That is 0.26 below its pair and outside the ±0.1 spread. MultiWOZ slips from 0.88 to 0.86, inside the spread.
3. **Calibration shows a small real gain.** At the same precision target (0.95), E12 fabricates 3.7% against 5.8% at about the same F1 (0.48 against 0.49). So part of the gain is a better ranking of answers, not just a higher threshold.

Verdict: not adopted. One seed with two resumes cannot separate a 2-point calibrated gain from noise, and the enum recall loss is beyond the seed spread. `--ema` stays in train.py and is off by default. The enum loss suggests the EMA lags too far behind the enum heads, which move most late in training. A later try could start the EMA later or use a shorter half-life (decay 0.999).

**E13: a later, shorter EMA (negative).** Same as E12, but the EMA starts at step 14,400 (`--ema-from 0.9`) with decay 0.999, a half-life of about 700 steps. The run went straight through, with no resumes.

| Run | Job F1 / fab. (common sets) | Job enum P / R / F1 / fab. | MultiWOZ F1 / fab. | Job F1 / fab. at precision 0.95 | Float/int agreement |
|---|---|---|---|---|---|
| E10 seed 1 | 0.73 / 11.9% | 0.59 / 0.37 / 0.45 / 23.7% | 0.88 / 7.7% | 0.49 / 5.8% | 0.977 |
| E12 seed 1 | 0.70 / 6.9% | 0.96 / 0.11 / 0.19 / 1.1% | 0.86 / 8.8% | 0.48 / 3.7% | 0.974 |
| E13 seed 1 | 0.72 / 8.2% | 0.64 / 0.16 / 0.26 / 2.2% | 0.86 / 9.6% | 0.43 / 5.7% | 0.982 |

The shorter average does not bring back enum recall: F1 is 0.26, still far below 0.45. So the enum loss is not lag. It comes with weight averaging itself, or with the different stream of training data that a seed-1 rerun sees. The fabrication gain shrinks to 3.7 points, inside the seed spread. The calibrated gain is gone (5.7% against 5.8%). Verdict: weight EMA is closed as a lever for this recipe. `--ema` stays off by default.

**Baseline B1: GLiNER2 base against Verbex E10.** `scripts/baseline_gliner2.py` runs GLiNER2 (`fastino/gliner2-base-v1`: 205M parameters, 846 MB float, Apache-2.0) and Verbex E10 seed 0 (12.5 MB integer model) on the same 400 documents per set. Both are scored with the same rules. GLiNER2's text answers go through Verbex's own leaf normalization, as the gold spans do. Only top-level leaves are scored, because GLiNER2's structures are flat. The job set and MultiWOZ have no nested leaves; the in-domain set loses 28% of its leaves. Enum and boolean fields go to GLiNER2 as `choices`. Timing is on a 16-thread CPU.

| System | Synth in-domain F1 / fab. | **Job (unseen schema) F1 / fab.** | Job P / R | MultiWOZ F1 / fab. | ms/doc (job / MultiWOZ) |
|---|---|---|---|---|---|
| Verbex E10 s0 | 0.96 / 0.0% | 0.71 / 4.0% | 0.91 / 0.58 | 0.85 / 7.8% | 101 / 120 |
| GLiNER2 @0.5 | 0.91 / 28.7% | **0.93** / 30.2% | 0.89 / 0.96 | 0.61 / 59.0% | 88 / 392 |
| GLiNER2 @0.9 | 0.91 / 21.8% | **0.93** / 27.2% | 0.90 / 0.95 | 0.65 / 30.6% | 88 / 392 |

Job F1 / fabrication by kind (date / integer / number / string / enum / boolean):

- Verbex: 0.96/0% · 0.79/0% · 0.54/0% · 0.77/9% · 0.38/3% · 0.49/2%
- GLiNER2 @0.9: 1.00/0% · 0.96/0% · 0.87/0% · 0.96/8% · 0.86/100% · 0.85/100%

1. **On an unseen schema, GLiNER2 is far better, and the gap is recall.** Its job F1 is 0.93 against 0.71. Most of its 27–30% fabrication comes from `choices` fields, which it always answers. On extractive fields it fabricates no more than Verbex (strings 8% against 9%, numbers 0% against 0%) and recalls far more: number F1 is 0.87 against 0.54.
2. **Verbex's abstention threshold cannot close the gap.** Negative margins (`calibrate_runs.py --scales -0.1 … -1`) raise job recall only from 0.58 to 0.73, at 28% fabrication, and F1 peaks at 0.75. Verbex's misses are wrong or missing spans, not values held back by caution.
3. **Verbex wins where it was trained.** On MultiWOZ it is ahead (0.85 against 0.65) and 3× faster on those longer documents, but MultiWOZ is in Verbex's training data. The synthetic in-domain set is Verbex's own generator. Neither is a zero-shot result for Verbex.
4. **Where Verbex already competes:** a 68× smaller file (12.5 MB against 846 MB), the same CPU speed on short documents and faster on long ones, bit-identical output on every platform, and no ungrounded values. **Where it does not yet:** zero-shot accuracy on new schemas, the main use case for both tools.

Verdict: Verbex is not yet an effective general-purpose alternative to GLiNER2. The gap comes from what it learned, not from its threshold: generalizing to new field names and descriptions needs far more diverse labelled data than one synthetic generator plus MultiWOZ. GLiNER2 is Apache-2.0, so it can serve as a free, local teacher. The next experiment distils it: GLiNER2 labels diverse real text against varied field inventories, and Verbex trains on those labels.

**E14: distilling GLiNER2 on web text (negative).** `scripts/distill_gliner2.py` cuts 30,000 windows of up to 1,200 characters from FineWeb-Edu. For each window, GLiNER2 is asked for 20 random fields from a 68-field general inventory: people, places, works, quantities, years, prices, and dates under their own names. No field uses a word of the job domain. Answers at confidence ≥ 0.85 become span labels, answers between 0.3 and 0.85 are ignored in the loss, and fields not returned become nulls. Each record keeps every answered field, then absent fields up to 8. The data has 50,431 spans, 132,510 nulls and 61,123 ignored fields. E14 is E10 seed 0 with `--data mwoz distill --data-frac 0.6`, so each real source gets 30% of batches.

| Run | Job F1 / fab. | Job P / R | Job string F1 / fab. | Job integer R | Job enum F1 / fab. | MultiWOZ F1 / fab. | Float/int agreement |
|---|---|---|---|---|---|---|---|
| E10 s0 | 0.71 / 4.0% | 0.91 / 0.58 | 0.77 / 9% | 0.65 | 0.38 / 3% | 0.85 / 7.8% | 0.978 |
| E14 | 0.66 / 24.6% | 0.73 / 0.60 | 0.71 / 40% | 0.18 | 0.59 / 42% | 0.74 / 12.2% | 0.968 |

Distillation made almost everything worse, far beyond the seed spread. Job fabrication is 6× higher, mostly on strings (9% to 40%). Integer recall collapses (0.65 to 0.18), and MultiWOZ loses 0.11 F1. The teacher's positives are often loose semantic matches ("website" → "political blogs"), so Verbex learned to point at related-looking spans. The integer fields in the inventory are almost all calendar years or large counts, so "integer" came to mean "year" and small counts like years of experience were dropped. Enum recall rose, but only by fabricating. Verdict: not adopted. The data and script are kept for a smaller, cleaner dose.

**E15: a smaller, cleaner distillation dose (negative).** The data is regenerated with `--pos 0.95` and ten more small-count integer fields (children, members, rank, episodes …): 40,667 spans, 134,884 nulls, 69,322 ignored. The mix is `--data mwoz mwoz mwoz distill --data-frac 0.53`, so MultiWOZ keeps its 40% of batches and the distilled data gets 13%.

| Run | Job F1 / fab. | Job string F1 / fab. | Job number / integer / date R | Job enum F1 / fab. | MultiWOZ F1 / fab. | Job fab. at precision 0.95 |
|---|---|---|---|---|---|---|
| E10 s0 | 0.71 / 4.0% | 0.77 / 9% | 0.40 / 0.65 / 0.93 | 0.38 / 3% | 0.85 / 7.8% | 2.1% |
| E14 | 0.66 / 24.6% | 0.71 / 40% | 0.38 / 0.18 / 0.96 | 0.59 / 42% | 0.74 / 12.2% | 2.2% |
| E15 | 0.67 / 18.9% | 0.69 / 42% | 0.65 / 0.45 / 0.68 | 0.51 / 24% | 0.86 / 9.4% | 7.3% |

A third of the dose and stricter labels protect MultiWOZ, but string fabrication on the job set stays at 42%. Even 13% distilled text teaches Verbex to fill a string field with a related-looking span. Number recall rises from 0.40 to 0.65, the one clear gain. Integer and date recall fall. Verdict: not adopted. String distillation from GLiNER2 is closed. Numeric-only distillation is left as a narrower follow-up.

**B2: few-shot race on real contracts (CUAD).** CUAD v1 has 510 commercial contracts labelled by lawyers (CC-BY-4.0). `scripts/cuad_to_records.py` turns each contract into two windows:

- **Cover:** the first 3,000 characters. Fields: document_name, party, agreement_date and effective_date.
- **Law:** about 2,000 characters around the governing-law clause. Field: governing_law, the jurisdiction only.

Short values are cut deterministically out of the lawyers' clauses. A value that exists but falls outside the window is ignored. Contracts are split by a hash of the title into 388 train and 122 test (244 records, 440 gold values, 64 gold nulls). Matching collapses whitespace, folds case and accepts any labelled party mention.

Zero-shot, GLiNER2 reaches F1 0.64 (34% fabrication), and Verbex E10 reaches 0.00: it abstains on raw contract text. `scripts/fewshot_cuad.py` then fine-tunes both on the first N training contracts.

- **Verbex:** starts from E10, 1,500 steps at lr 5e-4, 80% contracts and 20% synthetic replay. The exported integer model is scored. Agreement is 0.973–0.979.
- **GLiNER2:** library defaults, 10 epochs, bf16. fp16 AMP skipped every step in a smoke test.

| Contracts | Verbex F1 / fab. | GLiNER2 F1 / fab. | Verbex ms/doc | GLiNER2 ms/doc |
|---|---|---|---|---|
| 50 | 0.42 / 25% | 0.86 / 39% | 151 | 345 |
| 200 | 0.62 / 28% | 0.87 / 61% | 167 | 374 |
| 388 | 0.66 / 20% | 0.89 / 56% | 167 | 357 |

F1 for each field at 388 contracts (Verbex / GLiNER2):

| Field | Verbex | GLiNER2 |
|---|---|---|
| governing_law | 0.92 | 0.96 |
| agreement_date | 0.84 | 0.95 |
| effective_date | 0.74 | 0.75 |
| document_name | 0.60 | 0.95 |
| party | 0.36 | 0.81 |

GLiNER2 wins on F1 at every size and learns from far fewer examples. Verbex closes the gap only on short, pattern-like values (jurisdiction, dates). It still trails badly on long, free-form spans: titles and party names, which are often in capitals, broken across lines, or 5–15 words long. Verbex fabricates less than GLiNER2 (20% against 56%) and runs about 2× faster on CPU at 1/68 the size. However, its F1 gap of 0.23 on real business documents is the main shortfall. Likely causes:

- The span-length prior learned from synthetic data, where values are short.
- Too few fine-tuning steps for long-span heads.

**E16: word-edge span decoding (adopted).** On CUAD, most of Verbex's party and title errors were boundary errors: 'UNICATIONS CORPORATION', 'AL MAINTENANCE AGREEMENT', 'Yas', 'Strategic Alliance Agreemen'. The byte-level span head can put an edge in the middle of a word. The decoder now forbids span edges inside a run of ASCII letters or ASCII digits (§4.4). It is implemented in the engine's `best_span` and mirrored in train.py's float decoder. No retraining is needed. The same models are scored before and after:

| Set | Before F1 / fab. | Word edges F1 / fab. |
|---|---|---|
| Synthetic in-domain (E10) | 0.956 / 0.0% | **0.995** / 0.0% (string 0.92 → 1.00) |
| Job, unseen schema (E10) | 0.708 / 4.0% | 0.709 / 4.0% |
| MultiWOZ (E10) | 0.856 / 7.8% | 0.856 / 7.8% |
| CUAD, 50 contracts | 0.420 / 25.0% | **0.477** / 21.9% |
| CUAD, 388 contracts | 0.660 / 20.3% | **0.706** / 18.8% |

At 388 contracts, party F1 rises from 0.36 to 0.44, document_name from 0.60 to 0.68 and governing_law from 0.92 to 0.95. Float/integer agreement is unchanged or better on every set: in-domain 0.923 → 0.929, job 0.960 → 0.961, CUAD 0.828 → 0.851. Golden determinism digests are re-pinned. Verdict: adopted.

The gap to GLiNER2 on CUAD narrows from 0.23 to 0.18 F1. Two issues remain. Party names are still weak (0.44 against 0.81). The contract-tuned model also has low float/integer agreement on contracts (0.85): the float model abstains where the integer engine answers.

**E17: every labelled mention is a span target (adopted).** CUAD labels each mention of a party ("eGain Communications Corporation", "eGain"), and scoring accepts any of them. Training used only the first. The span loss now uses the log-sum-exp over every acceptable span (`span` plus `alts`) as the target. Only data with `alts` changes, and today that is CUAD. Retrained at 388 contracts with otherwise identical settings and word-edge decoding:

| | F1 | P | R | Fab. | Party F1 | Title F1 | Agreement |
|---|---|---|---|---|---|---|---|
| E16 (first mention only) | 0.706 | 0.74 | 0.67 | 18.8% | 0.44 | 0.68 | 0.979 |
| E17 (all mentions) | **0.725** | 0.76 | 0.69 | 23.4% | **0.55** | 0.65 | 0.989 |

Fabrication rises by 3 of the 64 null fields, which is within noise at this size. Verdict: adopted. The gap to GLiNER2 (0.89) is now 0.16 F1.

**E18: longer fine-tunes and a span "inside" head (both negative).** All runs use 388 contracts, word-edge decoding and the all-mentions loss.

| Run | F1 | Fab. | Party | Title | Agreement |
|---|---|---|---|---|---|
| E17: 1,500 steps, lr 5e-4 | 0.725 | 23.4% | 0.55 | 0.65 | 0.989 |
| 3,000 steps, lr 3e-4 | 0.725 | 23.4% | 0.56 | 0.68 | 0.988 |
| 3,000 steps, lr 5e-4 | 0.741 | 21.9% | 0.55 | 0.68 | 0.988 |
| 3,000 steps, lr 5e-4, inside head | 0.709 | 34.4% | 0.50 | 0.73 | 0.980 |

Training longer gains at most 0.016 F1 on a single seed, so it is not adopted as a default.

After E17, the 128 remaining errors break down as follows:

- 52 abstentions. Lowering the abstention margin would not fix them: of the 102 abstained leaves that had a candidate, only 24 had the right one.
- 26 spans that start too late ('August 2019' for "1 August 2019").
- 26 spans on the wrong entity.
- 13 spans that run too long.
- 9 spans that end too early.

The inside head adds a per-byte score summed over the span: `start_s + end_e + Σ inside_i`. It is zero-initialized, and prefix sums fold it into the start and end scores, so integer decoding stays O(n). It helped titles but raised fabrication from 22% to 34% and lowered every other field. Verdict: not adopted, and the code is reverted. A remaining lever is more realistic training documents with long multi-word names.

**E19: synthetic contract windows in base training (adopted).** `verbex_train/contracts_synth.py` generates 20,000 documents with no downloads. 65% are cover windows: filing headers with decoy dates, titles in capitals or with amendment prefixes, long multi-word party names with aliases, and 13 date formats. The other 35% are governing-law windows that include decoy jurisdictions (state of incorporation, venue, notice addresses). Text is hard-wrapped through values. Labels cover every mention of a value, and the role a field asks for is always named in the text. The recipe is E10's, with these contracts taking the 13% batch share that E15's distilled data used. Disclosure: the synthetic field-name synonyms include CUAD's key names (`party`, `document_name`, `effective_date`, …). No CUAD text is used, but the zero-shot CUAD number below is not a truly unseen schema.

| | in-domain | job | MultiWOZ | CUAD zero-shot | Agreement |
|---|---|---|---|---|---|
| E10 (3 seeds) | 0.94–0.95 | 0.708–0.726 / 4–12% | 0.855–0.876 | 0.00 | 0.978 |
| E19 | 0.974 / 1.9% | 0.694 / 10.3% | 0.865 / 7.5% | 0.547 / 28% | 0.990 |

The general sets stay within seed spread. Job is 0.014 below the lowest E10 seed, and its fabrication rate falls inside the seed range. CUAD few-shot results, with the same fine-tune recipe (1,500 steps, lr 5e-4) started from E19 rather than E10:

| Start | 50 contracts | 388 contracts | Party (388) | Title (388) | Agreement | ms/doc |
|---|---|---|---|---|---|---|
| E10 + E16/E17 | 0.477 | 0.725 / 23.4% | 0.55 | 0.65 | 0.989 | ~160 |
| E19 | **0.776** / 21.9% | **0.800** / 23.4% | **0.70** | **0.72** | 0.988 | 191–214 |
| GLiNER2 (B2) | 0.86 / 39% | 0.89 / 56% | | | | 345–374 |

With 50 contracts, Verbex now gets within 0.09 F1 of GLiNER2 at well under half its fabrication rate. The gap at 388 contracts is 0.09 F1. Verdict: adopted as the base for contract fine-tunes.

## 12. Repository map

```text
verbex/
  docs/DESIGN.md            this document
  crates/verbex-core/       integer engine, schema compiler, assembly (Rust, no float in engine)
  crates/verbex-cli/        `verbex extract` single binary
  crates/verbex-py/         Python binding (PyO3/maturin) -> `pip install verbex`
  crates/verbex-wasm/       JS/WASM binding (wasm-bindgen) -> `npm install verbex`
  crates/verbex-ffi/        C ABI (`include/verbex.h`, lib `verbex_c`) for C/C++/Go/C#/Java/...
  training/                 PyTorch model (QAT), data alignment, exporter
  tests/vectors/            shared Rust<->Python parity vectors
  .github/workflows/        cross-platform determinism matrix
```
