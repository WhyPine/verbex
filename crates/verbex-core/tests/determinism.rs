//! Cross-platform determinism check (DESIGN.md G3).
//!
//! A fixed random model runs on a fixed suite. The combined digest is pinned
//! below and CI runs this test on x86_64, aarch64 and wasm32. Any platform that
//! produces a different digest breaks the bit-exactness claim.
//!
//! If you intentionally change engine semantics, update GOLDEN and bump the
//! engine version: old outputs are no longer reproducible.

use verbex_core::canonical::{hex, sha256};
use verbex_core::testing::random_model_bytes;
use verbex_core::{Config, Extractor};

/// Pinned on engine 0.1.0. Verified identical on x86_64-pc-windows-msvc (debug,
/// release, target-cpu=native), i686-pc-windows-msvc and wasm32-wasip1 (Node WASI).
const GOLDEN: &str = "ff0a26d5b8e7fe2ed75b677e8aa717e8d0fa760c6847b448896f1685e9d1f80b";

fn suite() -> Vec<(String, serde_json::Value)> {
    // Embedded at compile time so the test runs without a filesystem (WASI, embedded).
    include_str!("../../../tests/suite.jsonl")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).unwrap();
            (v["text"].as_str().unwrap().to_string(), v["schema"].clone())
        })
        .collect()
}

#[test]
fn golden_suite_digest() {
    let ex = Extractor::from_bytes(&random_model_bytes(&Config::tiny(), 7)).unwrap();
    let mut all = String::new();
    for (text, schema) in suite() {
        // Full result (data + byte-offset provenance + warnings + run_id).
        all.push_str(&ex.extract_value(&text, &schema).unwrap().to_json());
        all.push('\n');
    }
    let digest = hex(&sha256(all.as_bytes()));
    println!("suite digest: {digest}");
    assert_eq!(digest, GOLDEN, "determinism digest changed on this platform");
}
