"""Hashed byte n-gram ids. Must match crates/verbex-core/src/hash.rs."""

FNV_OFFSET = 0x811C9DC5
FNV_PRIME = 0x01000193
_M32 = 0xFFFFFFFF


def fnv1a32(data: bytes) -> int:
    h = FNV_OFFSET
    for b in data:
        h ^= b
        h = (h * FNV_PRIME) & _M32
    return h


def ngram_bucket(data: bytes, i: int, n: int, buckets: int) -> int | None:
    """Bucket of the n-gram ending at byte i (inclusive), or None if too short."""
    if i + 1 < n:
        return None
    h = fnv1a32(data[i + 1 - n : i + 1])
    h ^= n
    h = (h * FNV_PRIME) & _M32
    return h % buckets


def ngram_ids_np(data: bytes, n_min: int, n_max: int, buckets: int):
    """Vectorized `ngram_ids` (numpy int64 array [K, len]); bit-identical."""
    import numpy as np

    a = np.frombuffer(data, dtype=np.uint8).astype(np.uint32)
    n_bytes = len(a)
    out = np.full((n_max + 1 - n_min, n_bytes), -1, dtype=np.int64)
    prime = np.uint32(FNV_PRIME)
    with np.errstate(over="ignore"):
        for k, n in enumerate(range(n_min, n_max + 1)):
            m = n_bytes - n + 1
            if m <= 0:
                continue
            h = np.full(m, FNV_OFFSET, dtype=np.uint32)
            for j in range(n):
                h = (h ^ a[j : j + m]) * prime
            h = (h ^ np.uint32(n)) * prime
            out[k, n - 1 :] = (h % np.uint32(buckets)).astype(np.int64)
    return out


def ngram_ids(data: bytes, n_min: int, n_max: int, buckets: int) -> list[list[int]]:
    """ids[k][i] for n = n_min + k; -1 where the n-gram does not exist."""
    out = []
    for n in range(n_min, n_max + 1):
        row = []
        for i in range(len(data)):
            b = ngram_bucket(data, i, n, buckets)
            row.append(-1 if b is None else b)
        out.append(row)
    return out
