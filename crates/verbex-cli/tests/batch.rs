//! `verbex batch` and `extract --strict`: ordering, per-line errors, exit codes.

use std::process::Command;

fn setup(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("verbex-cli-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let model = verbex_core::testing::random_model_bytes(&verbex_core::Config::tiny(), 7);
    std::fs::write(dir.join("m.vbx"), model).unwrap();
    std::fs::write(
        dir.join("s.json"),
        r#"{"type":"object","required":["invoice"],"properties":{"invoice":{"type":"string","pattern":"^INV-[0-9]{4}$"},"note":{"type":"string"}}}"#,
    )
    .unwrap();
    dir
}

fn verbex(dir: &std::path::Path, args: &[&str]) -> (i32, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_verbex"))
        .args(args)
        .args(["--model", dir.join("m.vbx").to_str().unwrap(), "--schema", dir.join("s.json").to_str().unwrap()])
        .output()
        .unwrap();
    (out.status.code().unwrap(), String::from_utf8(out.stdout).unwrap())
}

#[test]
fn batch_keeps_order_and_reports_bad_lines() {
    let dir = setup("batch");
    let input = dir.join("in.jsonl");
    std::fs::write(&input, "{\"id\":\"a\",\"text\":\"Invoice INV-0042\"}\n\"bare string\"\n\n{\"id\":3}\nnot json\n").unwrap();
    let (code, out) = verbex(&dir, &["batch", "--input", input.to_str().unwrap()]);
    let lines: Vec<serde_json::Value> = out.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(code, 1, "a failed line must fail the batch");
    assert_eq!(lines.iter().map(|l| l["line"].as_u64().unwrap()).collect::<Vec<_>>(), vec![1, 2, 4, 5]);
    assert_eq!(lines[0]["id"], "a");
    assert!(lines[0]["result"]["missing_required"].is_array());
    assert!(lines[2]["error"].as_str().unwrap().contains("\"text\""));
    assert_eq!(lines[2]["id"], 3);
    assert!(lines[3]["error"].as_str().unwrap().contains("invalid JSON"));

    // Same document through `extract` gives the same result as through `batch`.
    let doc = dir.join("doc.txt");
    std::fs::write(&doc, "Invoice INV-0042").unwrap();
    let (_, single) = verbex(&dir, &["extract", "--input", doc.to_str().unwrap()]);
    assert_eq!(serde_json::from_str::<serde_json::Value>(single.trim()).unwrap(), lines[0]["result"]);
}

#[test]
fn strict_exit_code_tracks_missing_required() {
    let dir = setup("strict");
    let doc = dir.join("doc.txt");
    std::fs::write(&doc, "nothing useful here").unwrap();
    let (loose, out) = verbex(&dir, &["extract", "--input", doc.to_str().unwrap()]);
    let r: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    let missing = !r["missing_required"].as_array().unwrap().is_empty();
    let (strict, _) = verbex(&dir, &["extract", "--strict", "--input", doc.to_str().unwrap()]);
    assert_eq!(loose, 0);
    assert_eq!(strict, if missing { 3 } else { 0 });
}
