//! Canonical JSON (RFC 8785 / JCS) with one documented deviation: numbers are
//! emitted as the exact decimal strings produced by `normalize`, never through
//! a float (DESIGN.md §6).

use serde_json::Value;

/// Output value tree. Numbers are exact decimal strings.
#[derive(Clone, Debug, PartialEq)]
pub enum OutValue {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<OutValue>),
    Obj(Vec<(String, OutValue)>),
}

impl OutValue {
    pub fn is_null(&self) -> bool {
        matches!(self, OutValue::Null)
    }

    /// Converts a scalar `serde_json::Value` (enum candidates).
    pub fn from_scalar(v: &Value) -> OutValue {
        match v {
            Value::Null => OutValue::Null,
            Value::Bool(b) => OutValue::Bool(*b),
            Value::Number(n) => OutValue::Num(n.to_string()),
            Value::String(s) => OutValue::Str(s.clone()),
            other => OutValue::Str(other.to_string()),
        }
    }
}

fn write_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\u{0C}' => out.push_str("\\f"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn utf16_key(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

pub fn write_canonical(out: &mut String, v: &OutValue) {
    match v {
        OutValue::Null => out.push_str("null"),
        OutValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        OutValue::Num(n) => out.push_str(n),
        OutValue::Str(s) => write_str(out, s),
        OutValue::Arr(items) => {
            out.push('[');
            for (i, it) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(out, it);
            }
            out.push(']');
        }
        OutValue::Obj(fields) => {
            let mut sorted: Vec<&(String, OutValue)> = fields.iter().collect();
            sorted.sort_by_key(|a| utf16_key(&a.0));
            out.push('{');
            for (i, (k, val)) in sorted.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_str(out, k);
                out.push(':');
                write_canonical(out, val);
            }
            out.push('}');
        }
    }
}

pub fn to_canonical(v: &OutValue) -> String {
    let mut s = String::new();
    write_canonical(&mut s, v);
    s
}

/// Canonicalizes an arbitrary `serde_json::Value` (used for schema hashing).
pub fn value_to_canonical(v: &Value) -> String {
    fn conv(v: &Value) -> OutValue {
        match v {
            Value::Array(a) => OutValue::Arr(a.iter().map(conv).collect()),
            Value::Object(m) => OutValue::Obj(m.iter().map(|(k, v)| (k.clone(), conv(v))).collect()),
            s => OutValue::from_scalar(s),
        }
    }
    to_canonical(&conv(v))
}

pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes).into()
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorted_and_escaped() {
        let v = OutValue::Obj(vec![
            ("b".into(), OutValue::Num("1.5".into())),
            ("a".into(), OutValue::Str("x\"\n\u{1}é".into())),
            ("€".into(), OutValue::Null),
            ("\u{1F600}".into(), OutValue::Bool(true)),
        ]);
        // UTF-16 order: "a" < "b" < "€" (0x20AC) < "😀" (surrogate 0xD83D).
        assert_eq!(to_canonical(&v), "{\"a\":\"x\\\"\\n\\u0001é\",\"b\":1.5,\"€\":null,\"😀\":true}");
    }
}
