"""Regenerates tests/vectors/patching.json from the Python reference.

The Rust test `patching_matches_shared_vectors` must pass on these vectors.
"""
import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from verbex_train.patching import DEFAULT_P_MAX, patch_starts  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
texts = {
    "invoice": "Total: $1,234.50\nDue 2024-03-12",
    "long_word": "internationalization supercalifragilistic",
    "spaces": "  leading and   trailing  ",
    "unicode": "Müller GmbH — 東京都 😀 ok",
    "punct_runs": "a...b!!??c--d",
    "control": "\x00\x01\x7f\x80\xff",
    "empty": "",
}
cases = [{"name": k, "bytes_hex": v.encode("utf-8", "surrogatepass").hex()} for k, v in texts.items()]
rng = random.Random(1234)
for i in range(20):
    b = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 200)))
    cases.append({"name": f"random_{i}", "bytes_hex": b.hex()})
for c in cases:
    c["starts"] = patch_starts(bytes.fromhex(c["bytes_hex"]), DEFAULT_P_MAX)
out = ROOT / "tests" / "vectors" / "patching.json"
out.write_text(json.dumps({"p_max": DEFAULT_P_MAX, "cases": cases}, indent=1), encoding="utf-8")
print(f"wrote {len(cases)} cases to {out}")
