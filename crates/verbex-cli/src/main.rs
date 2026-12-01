//! `verbex` CLI.
//!
//! ```text
//! verbex extract --model m.vbx --schema schema.json [--input doc.txt] [--data-only] [--strict]
//!     --strict: exit with code 3 (output still printed) when a `required` field is null
//! verbex spec [--config base|tiny|path.json]      # tensor spec for the exporter
//! verbex random-model --out m.vbx [--config tiny] [--seed 0]
//! verbex hash-suite --model m.vbx --suite tests/suite.jsonl   # determinism check
//! ```

use std::io::Read;
use std::process::ExitCode;
use verbex_core::model::{param_spec, Config};
use verbex_core::{testing, Extractor};

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn load_config(spec: Option<String>) -> Result<Config, String> {
    match spec.as_deref() {
        None | Some("base") => Ok(Config::base()),
        Some("tiny") => Ok(Config::tiny()),
        Some(path) => {
            let s = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
            serde_json::from_str(&s).map_err(|e| format!("{path}: {e}"))
        }
    }
}

/// Exit code for `extract --strict` when required fields are missing.
const EXIT_INCOMPLETE: u8 = 3;

/// Marker carried through `run`'s error string so `main` can pick the exit code.
struct Incomplete(String);

impl From<Incomplete> for String {
    fn from(i: Incomplete) -> String {
        format!("{INCOMPLETE_PREFIX}{}", i.0)
    }
}

const INCOMPLETE_PREFIX: &str = "required fields missing: ";

fn run(args: Vec<String>) -> Result<(), String> {
    let cmd = args.first().map(String::as_str).unwrap_or("help");
    match cmd {
        "extract" => {
            let model = arg(&args, "--model").ok_or("--model is required")?;
            let schema_path = arg(&args, "--schema").ok_or("--schema is required")?;
            let schema = std::fs::read_to_string(&schema_path).map_err(|e| format!("{schema_path}: {e}"))?;
            let text = match arg(&args, "--input") {
                Some(p) => std::fs::read_to_string(&p).map_err(|e| format!("{p}: {e}"))?,
                None => {
                    let mut s = String::new();
                    std::io::stdin().read_to_string(&mut s).map_err(|e| e.to_string())?;
                    s
                }
            };
            let ex = Extractor::from_file(&model).map_err(|e| e.to_string())?;
            let out = ex.extract(&text, &schema).map_err(|e| e.to_string())?;
            if args.iter().any(|a| a == "--data-only") {
                println!("{}", out.data);
            } else {
                println!("{}", out.to_json());
            }
            for w in &out.warnings {
                eprintln!("warning: {w}");
            }
            if args.iter().any(|a| a == "--strict") && !out.missing_required.is_empty() {
                return Err(Incomplete(out.missing_required.join(", ")).into());
            }
        }
        "spec" => {
            let c = load_config(arg(&args, "--config"))?;
            let spec = param_spec(&c);
            let out = serde_json::json!({"config": c, "spec": spec});
            println!("{}", serde_json::to_string_pretty(&out).unwrap());
        }
        "plan" => {
            let schema_path = arg(&args, "--schema").ok_or("--schema is required")?;
            let schema = std::fs::read_to_string(&schema_path).map_err(|e| format!("{schema_path}: {e}"))?;
            let plan = verbex_core::schema::compile_str(&schema).map_err(|e| e.to_string())?;
            println!("{}", serde_json::to_string_pretty(&verbex_core::schema::plan_json(&plan)).unwrap());
        }
        "bench" => {
            // verbex bench [--config base] [--bytes 4000] [--fields 10]
            let c = load_config(arg(&args, "--config"))?;
            let n: usize = arg(&args, "--bytes").and_then(|s| s.parse().ok()).unwrap_or(4000);
            let fields: usize = arg(&args, "--fields").and_then(|s| s.parse().ok()).unwrap_or(10);
            let t0 = std::time::Instant::now();
            let ex = Extractor::from_bytes(&testing::random_model_bytes(&c, 0)).map_err(|e| e.to_string())?;
            eprintln!("model load: {:.2?}", t0.elapsed());
            let base = "Invoice 4471 from ACME Corp, total due $1,234.50 by 2024-03-12. ";
            let text: String = base.repeat(n / base.len() + 1)[..n].to_string();
            let props: serde_json::Map<String, serde_json::Value> = (0..fields)
                .map(|i| (format!("field_{i}"), serde_json::json!({"type": "string"})))
                .collect();
            let schema = serde_json::json!({"type": "object", "properties": props});
            let t1 = std::time::Instant::now();
            let out = ex.extract_value(&text, &schema).map_err(|e| e.to_string())?;
            let dt = t1.elapsed();
            println!(
                "{} bytes, {} fields: {:.2?} ({:.0} bytes/s) hash {}",
                n, fields, dt, n as f64 / dt.as_secs_f64(), &out.output_hash[..12]
            );
        }
        "random-model" => {
            let out = arg(&args, "--out").ok_or("--out is required")?;
            let c = load_config(arg(&args, "--config").or(Some("tiny".into())))?;
            let seed: u64 = arg(&args, "--seed").map(|s| s.parse().map_err(|_| "bad --seed")).transpose()?.unwrap_or(0);
            std::fs::write(&out, testing::random_model_bytes(&c, seed)).map_err(|e| e.to_string())?;
            eprintln!("wrote {out}");
        }
        "hash-suite" => {
            // Each line: {"text": "...", "schema": {...}}. Prints one output_hash
            // per line plus a combined digest; compare across platforms.
            let model = arg(&args, "--model").ok_or("--model is required")?;
            let suite = arg(&args, "--suite").ok_or("--suite is required")?;
            let ex = Extractor::from_file(&model).map_err(|e| e.to_string())?;
            let body = std::fs::read_to_string(&suite).map_err(|e| e.to_string())?;
            let mut all = String::new();
            for (i, line) in body.lines().filter(|l| !l.trim().is_empty()).enumerate() {
                let v: serde_json::Value = serde_json::from_str(line).map_err(|e| format!("line {}: {e}", i + 1))?;
                let text = v["text"].as_str().ok_or("missing text")?;
                let out = ex.extract_value(text, &v["schema"]).map_err(|e| e.to_string())?;
                println!("{} {}", i + 1, out.output_hash);
                all.push_str(&out.output_hash);
            }
            println!("suite {}", verbex_core::canonical::hex(&verbex_core::canonical::sha256(all.as_bytes())));
        }
        _ => {
            eprintln!(
                "usage:\n  verbex extract --model M.vbx --schema S.json [--input DOC] [--data-only]\n  \
                 verbex spec [--config base|tiny|FILE]\n  verbex random-model --out M.vbx [--config tiny] [--seed N]\n  \
                 verbex hash-suite --model M.vbx --suite SUITE.jsonl"
            );
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) if e.starts_with(INCOMPLETE_PREFIX) => {
            eprintln!("incomplete: {e}");
            ExitCode::from(EXIT_INCOMPLETE)
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
