//! Hashed byte n-gram ids (BLT-style hash embeddings). Mirrored in
//! `training/verbex_train/hashing.py`.

pub const FNV_OFFSET: u32 = 0x811C_9DC5;
pub const FNV_PRIME: u32 = 0x0100_0193;

#[inline]
pub fn fnv1a32(bytes: &[u8]) -> u32 {
    let mut h = FNV_OFFSET;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Bucket id of the n-gram ending at byte `i` (inclusive), or `None` if `i + 1 < n`.
/// The n-gram length is mixed in so different n use disjoint hash streams.
#[inline]
pub fn ngram_bucket(bytes: &[u8], i: usize, n: usize, buckets: u32) -> Option<u32> {
    if i + 1 < n {
        return None;
    }
    let mut h = fnv1a32(&bytes[i + 1 - n..=i]);
    h ^= n as u32;
    h = h.wrapping_mul(FNV_PRIME);
    Some(h % buckets)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn known_vectors() {
        assert_eq!(fnv1a32(b""), 0x811C9DC5);
        assert_eq!(fnv1a32(b"a"), 0xE40C292C);
        assert_eq!(fnv1a32(b"foobar"), 0xBF9CF968);
        assert_eq!(ngram_bucket(b"ab", 0, 3, 100), None);
    }
}
