//! Schema validation keywords enforced exactly after normalization.

use serde_json::json;
use verbex_core::schema::FieldPlan;
use verbex_core::{Extractor, Prediction, Predictor, Result};

/// Points every leaf at the first occurrence of its own path's literal value.
struct Find(Vec<(&'static str, &'static str)>);

impl Predictor for Find {
    fn predict(&self, text: &[u8], plan: &FieldPlan) -> Result<Vec<Prediction>> {
        let t = std::str::from_utf8(text).unwrap();
        Ok(plan
            .leaves
            .iter()
            .map(|l| match self.0.iter().find(|(p, _)| *p == l.path_str) {
                Some((_, lit)) => t.find(lit).map(|i| Prediction::Span { start: i, end: i + lit.len() }).unwrap_or(Prediction::Null),
                None => Prediction::Null,
            })
            .collect())
    }
    fn fingerprint(&self) -> [u8; 32] {
        [0; 32]
    }
}

const TEXT: &str = "Qty: 0 | Price: $1,000.00 | Discount: 15% | Code: AB | Ref: ABCDEFGHIJK | Temp: -3";

fn run(schema: serde_json::Value, picks: Vec<(&'static str, &'static str)>) -> (serde_json::Value, Vec<String>) {
    let out = Extractor::with_predictor(Find(picks)).extract_value(TEXT, &schema).unwrap();
    (serde_json::from_str(&out.data).unwrap(), out.warnings)
}

#[test]
fn numeric_bounds_are_exact() {
    let schema = json!({"type": "object", "properties": {
        "qty": {"type": "integer", "minimum": 1},
        "price": {"type": "number", "maximum": 1000},
        "price_x": {"type": "number", "exclusiveMaximum": 1000},
        "discount": {"type": "number", "minimum": 0, "maximum": 100},
        "temp": {"type": "integer", "minimum": -3},
        "temp_x": {"type": "integer", "exclusiveMinimum": -3},
        "temp_draft4": {"type": "integer", "minimum": -3, "exclusiveMinimum": true}
    }});
    let (data, warnings) = run(schema, vec![
        ("qty", "0"), ("price", "$1,000.00"), ("price_x", "$1,000.00"), ("discount", "15%"),
        ("temp", "-3"), ("temp_x", "-3"), ("temp_draft4", "-3"),
    ]);
    assert_eq!(data["qty"], serde_json::Value::Null, "0 < minimum 1");
    assert_eq!(data["price"], json!(1000), "1000 <= maximum 1000");
    assert_eq!(data["price_x"], serde_json::Value::Null, "1000 is not < exclusiveMaximum 1000");
    assert_eq!(data["discount"], json!(15));
    assert_eq!(data["temp"], json!(-3));
    assert_eq!(data["temp_x"], serde_json::Value::Null);
    assert_eq!(data["temp_draft4"], serde_json::Value::Null, "draft-4 boolean exclusiveMinimum");
    assert!(warnings.iter().any(|w| w.contains("qty") && w.contains("'minimum'")));
    assert!(!warnings.iter().any(|w| w.contains("not enforced")));
}

#[test]
fn string_lengths_count_characters() {
    let schema = json!({"type": "object", "properties": {
        "code": {"type": "string", "minLength": 3},
        "reference": {"type": "string", "maxLength": 10},
        "ok": {"type": "string", "minLength": 2, "maxLength": 2}
    }});
    let (data, _) = run(schema, vec![("code", "AB"), ("reference", "ABCDEFGHIJK"), ("ok", "AB")]);
    assert_eq!(data["code"], serde_json::Value::Null);
    assert_eq!(data["reference"], serde_json::Value::Null);
    assert_eq!(data["ok"], json!("AB"));
}

#[test]
fn bad_constraint_values_are_rejected() {
    let bad = json!({"type": "object", "properties": {"a": {"type": "number", "minimum": "5"}}});
    assert!(verbex_core::schema::compile(&bad).is_err());
    let bad = json!({"type": "object", "properties": {"a": {"type": "string", "maxLength": -1}}});
    assert!(verbex_core::schema::compile(&bad).is_err());
}
