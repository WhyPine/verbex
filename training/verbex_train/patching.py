"""Deterministic byte patching. Must match crates/verbex-core/src/patch.rs exactly.

Both are checked against tests/vectors/patching.json.
"""

DEFAULT_P_MAX = 8

_SPACE = frozenset(b" \t\n\x0b\x0c\r")


def _cls(b: int) -> int:
    """0 = space, 1 = word, 2 = punct."""
    if b in _SPACE:
        return 0
    if (0x61 <= b <= 0x7A) or (0x41 <= b <= 0x5A) or (0x30 <= b <= 0x39) or b >= 0x80:
        return 1
    return 2


def patch_starts(data: bytes, p_max: int = DEFAULT_P_MAX) -> list[int]:
    if p_max < 1:
        raise ValueError("p_max must be >= 1")
    starts: list[int] = []
    cur = 0
    prev = -1
    for i, b in enumerate(data):
        c = _cls(b)
        if i == 0 or cur == p_max or c == 2 or (c == 1 and prev != 1):
            starts.append(i)
            cur = 0
        cur += 1
        prev = c
    return starts


def patch_index_of_bytes(starts: list[int], n: int) -> list[int]:
    out = [0] * n
    for k, s in enumerate(starts):
        e = starts[k + 1] if k + 1 < len(starts) else n
        for i in range(s, e):
            out[i] = k
    return out
