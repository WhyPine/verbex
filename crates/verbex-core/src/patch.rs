//! Deterministic byte patching (DESIGN.md §4.2).
//!
//! Must stay bit-identical to `training/verbex_train/patching.py`; both are
//! checked against `tests/vectors/patching.json`.

/// Default maximum patch length in bytes.
pub const DEFAULT_P_MAX: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    Space,
    Word,
    Punct,
}

#[inline]
fn class(b: u8) -> Class {
    match b {
        b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r' => Class::Space,
        b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | 0x80..=0xFF => Class::Word,
        _ => Class::Punct,
    }
}

/// Returns patch start offsets. `starts[0] == 0` for non-empty input; patch `k`
/// covers `starts[k]..starts[k+1]` (or `..len` for the last one).
pub fn patch_starts(bytes: &[u8], p_max: usize) -> Vec<usize> {
    assert!(p_max >= 1, "p_max must be >= 1");
    let mut starts = Vec::with_capacity(bytes.len() / 4 + 1);
    let mut cur_len = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let c = class(b);
        let new_patch = i == 0
            || cur_len == p_max
            || c == Class::Punct
            || (c == Class::Word && class(bytes[i - 1]) != Class::Word);
        if new_patch {
            starts.push(i);
            cur_len = 0;
        }
        cur_len += 1;
    }
    starts
}

/// Maps every byte to the index of the patch containing it.
pub fn patch_index_of_bytes(starts: &[usize], len: usize) -> Vec<u32> {
    let mut out = vec![0u32; len];
    for (k, &s) in starts.iter().enumerate() {
        let e = starts.get(k + 1).copied().unwrap_or(len);
        for slot in &mut out[s..e] {
            *slot = k as u32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(s: &str) -> Vec<&str> {
        let b = s.as_bytes();
        let st = patch_starts(b, DEFAULT_P_MAX);
        st.iter()
            .enumerate()
            .map(|(k, &a)| {
                let e = st.get(k + 1).copied().unwrap_or(b.len());
                std::str::from_utf8(&b[a..e]).unwrap()
            })
            .collect()
    }

    #[test]
    fn basic() {
        assert_eq!(split("Total: $1,234.50"), vec!["Total", ": ", "$", "1", ",", "234", ".", "50"]);
        assert_eq!(split("hello  world"), vec!["hello  ", "world"]);
        assert_eq!(split("internationalization"), vec!["internat", "ionaliza", "tion"]);
        assert!(patch_starts(b"", 8).is_empty());
    }

    #[test]
    fn leading_space_is_own_patch() {
        assert_eq!(split("  ab"), vec!["  ", "ab"]);
    }
}
