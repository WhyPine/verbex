use serde_json::json;
use verbex_core::schema::FieldPlan;
use verbex_core::testing::random_model_bytes;
use verbex_core::{Config, Extractor, Prediction, Predictor, Result};

/// Oracle predictor: for each leaf path, either a literal to locate in the text
/// (first occurrence) or a choice index. Stands in for a trained model.
struct Oracle(Vec<(&'static str, Answer)>);
enum Answer {
    Find(&'static str),
    Choice(usize),
}

impl Predictor for Oracle {
    fn predict(&self, text: &[u8], plan: &FieldPlan) -> Result<Vec<Prediction>> {
        let t = std::str::from_utf8(text).unwrap();
        Ok(plan
            .leaves
            .iter()
            .map(|l| match self.0.iter().find(|(p, _)| *p == l.path_str) {
                Some((_, Answer::Find(s))) => t
                    .find(s)
                    .map(|i| Prediction::Span { start: i, end: i + s.len() })
                    .unwrap_or(Prediction::Null),
                Some((_, Answer::Choice(k))) => Prediction::Choice(*k),
                None => Prediction::Null,
            })
            .collect())
    }
    fn fingerprint(&self) -> [u8; 32] {
        [0; 32]
    }
}

fn invoice_schema() -> serde_json::Value {
    json!({
        "type": "object",
        "required": ["vendor", "total", "po_number"],
        "properties": {
            "vendor": {"type": "string", "description": "Seller name"},
            "total": {"type": "number"},
            "date": {"type": "string", "format": "date", "x-verbex-dayfirst": true},
            "paid": {"type": "boolean"},
            "po_number": {"type": ["string", "null"]},
            "items": {"type": "array", "maxItems": 3, "items": {"type": "object", "properties": {
                "name": {"type": "string"}, "qty": {"type": "integer"}
            }}}
        }
    })
}

const INVOICE: &str = "ACME Café Ltd.\nDate: 05/03/2024\n2 x Widget\n10 x Gadget\nTOTAL: €1.234,50\nStatus: PAID";

#[test]
fn oracle_end_to_end() {
    let ex = Extractor::with_predictor(Oracle(vec![
        ("vendor", Answer::Find("ACME Café Ltd")),
        ("total", Answer::Find("€1.234,50")),
        ("date", Answer::Find("05/03/2024")),
        ("paid", Answer::Choice(1)),
        // Slot 0 empty, slots 1 and 2 present -> compacted to items[0], items[1].
        ("items[1].name", Answer::Find("Widget")),
        ("items[1].qty", Answer::Find("\n2 ")), // the real "2", not the one inside "2024"
        ("items[2].name", Answer::Find("Gadget")),
        ("items[2].qty", Answer::Find("10")),
    ]));
    let out = ex.extract_value(INVOICE, &invoice_schema()).unwrap();
    assert_eq!(
        out.data,
        r#"{"date":"2024-03-05","items":[{"name":"Widget","qty":2},{"name":"Gadget","qty":10}],"paid":true,"po_number":null,"total":1234.5,"vendor":"ACME Café Ltd"}"#
    );
    // Every non-null extracted value is backed by source bytes.
    for p in &out.provenance {
        assert_eq!(&INVOICE.as_bytes()[p.start..p.end], p.text.as_bytes());
    }
    let paths: Vec<_> = out.provenance.iter().map(|p| p.path.as_str()).collect();
    assert_eq!(paths, ["vendor", "total", "date", "items[0].name", "items[0].qty", "items[1].name", "items[1].qty"]);
    assert!(out.warnings.iter().any(|w| w.contains("po_number") && w.contains("required")));
}

#[test]
fn unparseable_number_becomes_null() {
    let ex = Extractor::with_predictor(Oracle(vec![("total", Answer::Find("TOTAL"))]));
    let out = ex.extract_value(INVOICE, &invoice_schema()).unwrap();
    assert!(out.data.contains("\"total\":null"));
    assert!(out.warnings.iter().any(|w| w.contains("could not parse")));
}

fn tiny() -> Extractor {
    Extractor::from_bytes(&random_model_bytes(&Config::tiny(), 7)).unwrap()
}

#[test]
fn random_model_is_deterministic_and_valid() {
    let ex = tiny();
    let a = ex.extract_value(INVOICE, &invoice_schema()).unwrap();
    let b = ex.extract_value(INVOICE, &invoice_schema()).unwrap();
    assert_eq!(a.data, b.data);
    assert_eq!(a.output_hash, b.output_hash);
    assert_eq!(a.run_id, b.run_id);
    // Output always parses and every provenance entry points at real bytes.
    let _: serde_json::Value = serde_json::from_str(&a.data).unwrap();
    for p in &a.provenance {
        assert_eq!(&INVOICE.as_bytes()[p.start..p.end], p.text.as_bytes());
    }
}

#[test]
fn fields_are_independent() {
    // Adding fields or reordering properties must not change other fields.
    let ex = tiny();
    let one = json!({"type": "object", "properties": {"vendor": {"type": "string", "description": "Seller name"}}});
    let mut big = invoice_schema();
    big["properties"]["zzz_extra"] = json!({"type": "string"});
    let a: serde_json::Value = serde_json::from_str(&ex.extract_value(INVOICE, &one).unwrap().data).unwrap();
    let b: serde_json::Value = serde_json::from_str(&ex.extract_value(INVOICE, &big).unwrap().data).unwrap();
    assert_eq!(a["vendor"], b["vendor"]);
}

#[test]
fn threads_agree() {
    let ex = std::sync::Arc::new(tiny());
    let base = ex.extract_value(INVOICE, &invoice_schema()).unwrap().output_hash;
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let ex = ex.clone();
            std::thread::spawn(move || ex.extract_value(INVOICE, &invoice_schema()).unwrap().output_hash)
        })
        .collect();
    for h in handles {
        assert_eq!(h.join().unwrap(), base);
    }
}

#[test]
fn thread_count_does_not_change_output() {
    // Big enough that the parallel paths (matmul row splits, attention rows,
    // per-field fan-out) actually engage.
    let mut c = Config::tiny();
    c.d_model = 128;
    c.d_ff = 256;
    c.d_local = 64;
    c.d_ff_local = 128;
    let ex = Extractor::from_bytes(&random_model_bytes(&c, 11)).unwrap();
    let text = INVOICE.repeat(12);
    let mut hashes = Vec::new();
    for t in [1, 2, 3, 8] {
        verbex_core::par::set_threads(t);
        hashes.push(ex.extract_value(&text, &invoice_schema()).unwrap().to_json());
    }
    verbex_core::par::set_threads(0);
    assert!(hashes.windows(2).all(|w| w[0] == w[1]), "output depends on thread count");
}

#[test]
fn store_roundtrip_and_spec_match() {
    let bytes = random_model_bytes(&Config::tiny(), 3);
    let store = verbex_core::store::TensorStore::from_bytes(&bytes).unwrap();
    assert_eq!(store.to_bytes(), bytes);
    let spec = verbex_core::model::param_spec(&Config::tiny());
    assert_eq!(store.tensors.len(), spec.tensors.len());
    assert_eq!(store.scalars.len(), spec.scalars.len());
}

#[test]
fn long_documents_are_windowed() {
    let mut c = Config::tiny();
    c.max_doc_bytes = 128;
    c.max_span = 32;
    let ex = Extractor::from_bytes(&random_model_bytes(&c, 1)).unwrap();
    let text = INVOICE.repeat(10); // ~900 bytes -> many windows
    let a = ex.extract_value(&text, &invoice_schema()).unwrap();
    for p in &a.provenance {
        assert_eq!(&text.as_bytes()[p.start..p.end], p.text.as_bytes());
    }
    verbex_core::par::set_threads(1);
    let b = ex.extract_value(&text, &invoice_schema()).unwrap();
    verbex_core::par::set_threads(0);
    assert_eq!(a.to_json(), b.to_json());
}

#[test]
fn window_merge_rules() {
    use verbex_core::model::LeafDecision;
    use verbex_core::window::merge;
    let schema = json!({"type": "object", "properties": {
        "total": {"type": "number"},
        "tags": {"type": "array", "maxItems": 2, "items": {"type": "string"}}
    }});
    let plan = verbex_core::schema::compile(&schema).unwrap(); // leaves: total, tags[0], tags[1]
    let d = |p: Prediction, best: i64, null: i64| LeafDecision {
        prediction: if best > null { p.clone() } else { Prediction::Null },
        candidate: Some(p),
        best_logit: Some(best),
        null_logit: null,
    margin: 0,
    };
    let span = |s, e| Prediction::Span { start: s, end: e };
    let w0 = vec![d(span(0, 2), 5, 1), d(span(10, 12), 9, 0), d(span(20, 22), 9, 0)];
    // Window 1: stronger total; tags repeat one item (overlap) and add a new one.
    let w1 = vec![d(span(50, 52), 9, 1), d(span(20, 22), 9, 0), d(span(60, 62), 9, 0)];
    let out = merge(&plan, &[w0.clone(), w1.clone()]);
    assert_eq!(out[0], span(50, 52), "strongest window wins");
    assert_eq!(out[1], span(10, 12), "array items in document order");
    assert_eq!(out[2], span(20, 22), "duplicate from overlap dropped, then truncated to maxItems");
    // Equal lead: earliest window wins.
    let w1b = vec![d(span(50, 52), 5, 1), w1[1].clone(), w1[2].clone()];
    assert_eq!(merge(&plan, &[w0.clone(), w1b])[0], span(0, 2));
    // Abstained everywhere -> null.
    let none = vec![d(span(0, 1), 0, 3), d(span(0, 1), 0, 3), d(span(0, 1), 0, 3)];
    assert_eq!(merge(&plan, &[none.clone(), none]), vec![Prediction::Null; 3]);
}

#[test]
fn patching_matches_shared_vectors() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/vectors/patching.json");
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let p_max = v["p_max"].as_u64().unwrap() as usize;
    for case in v["cases"].as_array().unwrap() {
        let bytes: Vec<u8> = case["bytes_hex"]
            .as_str()
            .unwrap()
            .as_bytes()
            .chunks(2)
            .map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap())
            .collect();
        let want: Vec<usize> = case["starts"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        assert_eq!(verbex_core::patch::patch_starts(&bytes, p_max), want, "case {}", case["name"]);
    }
}

#[test]
fn typed_spans_must_not_cut_tokens() {
    let text = "Amount due: $9707.99 total";
    let schema = json!({"type": "object", "properties": {"amount": {"type": "number"}, "note": {"type": "string"}}});
    let ex = Extractor::with_predictor(Oracle(vec![("amount", Answer::Find("7.99")), ("note", Answer::Find("mount"))]));
    let out = ex.extract_value(text, &schema).unwrap();
    // A number cut out of the middle of "9707.99" is rejected; strings may be substrings.
    assert_eq!(out.data, r#"{"amount":null,"note":"mount"}"#);
    assert!(out.warnings.iter().any(|w| w.contains("cuts through")));
    let ok = Extractor::with_predictor(Oracle(vec![("amount", Answer::Find("$9707.99"))]));
    assert_eq!(ok.extract_value(text, &schema).unwrap().data, r#"{"amount":9707.99,"note":null}"#);
    assert!(!verbex_core::assemble::cuts_token(b"9707.99", 0, 7));
    assert!(verbex_core::assemble::cuts_token(b"1,250.00", 0, 7));
}
