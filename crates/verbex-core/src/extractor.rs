//! Public entry point: `Extractor::extract(text, schema)`.

use crate::assemble::{assemble, Provenance};
use crate::canonical::{hex, to_canonical, value_to_canonical};
use crate::error::Result;
use crate::model::Model;
use crate::predict::Predictor;
use crate::schema::{compile, FieldPlan};
use serde::Serialize;
use sha2::{Digest, Sha256};

pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Clone, Debug, Serialize)]
pub struct Extraction {
    /// Canonical JSON text of the extracted data (exact decimals, sorted keys).
    pub data: String,
    pub provenance: Vec<Provenance>,
    pub warnings: Vec<String>,
    /// Output paths of schema-`required` fields that are null (empty = complete).
    /// Pipelines can route on this without parsing warning text.
    pub missing_required: Vec<String>,
    /// SHA-256 of `data` (hex). Identical across platforms for the same inputs.
    pub output_hash: String,
    /// SHA-256 over (model, engine version, canonical schema, text): a stable
    /// cache key for "one output per input".
    pub run_id: String,
}

impl Extraction {
    /// The full result as a JSON object string (data embedded as JSON).
    pub fn to_json(&self) -> String {
        let mut s = String::from("{\"data\":");
        s.push_str(&self.data);
        s.push_str(",\"provenance\":");
        s.push_str(&serde_json::to_string(&self.provenance).unwrap());
        s.push_str(",\"warnings\":");
        s.push_str(&serde_json::to_string(&self.warnings).unwrap());
        s.push_str(",\"missing_required\":");
        s.push_str(&serde_json::to_string(&self.missing_required).unwrap());
        s.push_str(",\"output_hash\":\"");
        s.push_str(&self.output_hash);
        s.push_str("\",\"run_id\":\"");
        s.push_str(&self.run_id);
        s.push_str("\"}");
        s
    }
}

pub struct Extractor<P: Predictor = Model> {
    predictor: P,
}

impl Extractor<Model> {
    /// Loads a `.vbx` model from bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Ok(Extractor { predictor: Model::from_bytes(bytes)? })
    }

    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let bytes = std::fs::read(path.as_ref())
            .map_err(|e| crate::Error::Model(format!("cannot read {}: {e}", path.as_ref().display())))?;
        Self::from_bytes(&bytes)
    }
}

impl Extractor<Model> {
    /// Calibration data: for every leaf, the best candidate across windows and
    /// its raw lead over null (`best_logit - null_logit`, margin not applied).
    /// The leaf is emitted iff `lead > margin[kind]`.
    pub fn leaf_scores(&self, text: &str, schema: &serde_json::Value) -> Result<serde_json::Value> {
        let plan = compile(schema)?;
        let windows = self.predictor.decide_windows(text.as_bytes(), &plan)?;
        let leaves: Vec<serde_json::Value> = plan
            .leaves
            .iter()
            .enumerate()
            .map(|(i, leaf)| {
                let mut best: Option<(i64, &crate::Prediction)> = None;
                for w in &windows {
                    let d = &w[i];
                    if let (Some(b), Some(p)) = (d.best_logit, d.candidate.as_ref()) {
                        let lead = b - d.null_logit;
                        if best.is_none_or(|(x, _)| lead > x) {
                            best = Some((lead, p));
                        }
                    }
                }
                let value = best.and_then(|(_, p)| crate::assemble::emitted_value(leaf, p, text.as_bytes()));
                let (lead, cand) = match best {
                    Some((l, crate::Prediction::Span { start, end })) => (Some(l), serde_json::json!({"span": [start, end]})),
                    Some((l, crate::Prediction::Choice(k))) => (Some(l), serde_json::json!({"choice": k})),
                    _ => (None, serde_json::Value::Null),
                };
                serde_json::json!({
                    "path": leaf.path_str, "kind": leaf.kind.name(),
                    "margin_index": crate::model::margin_index(&leaf.kind),
                    "lead": lead, "candidate": cand, "value": value,
                })
            })
            .collect();
        Ok(serde_json::json!({"leaves": leaves}))
    }
}

impl<P: Predictor> Extractor<P> {
    pub fn with_predictor(predictor: P) -> Self {
        Extractor { predictor }
    }

    pub fn model_hash(&self) -> String {
        hex(&self.predictor.fingerprint())
    }

    /// Extracts with a schema given as JSON text.
    pub fn extract(&self, text: &str, schema_json: &str) -> Result<Extraction> {
        let schema: serde_json::Value = serde_json::from_str(schema_json)
            .map_err(|e| crate::Error::Schema(format!("invalid JSON: {e}")))?;
        self.extract_value(text, &schema)
    }

    pub fn extract_value(&self, text: &str, schema: &serde_json::Value) -> Result<Extraction> {
        let plan = compile(schema)?;
        let run_id = self.run_id(text, schema);
        self.extract_plan(text, &plan, run_id)
    }

    fn run_id(&self, text: &str, schema: &serde_json::Value) -> String {
        let mut h = Sha256::new();
        h.update(self.predictor.fingerprint());
        h.update(ENGINE_VERSION.as_bytes());
        h.update([0]);
        h.update(value_to_canonical(schema).as_bytes());
        h.update([0]);
        h.update(text.as_bytes());
        hex(&h.finalize())
    }

    pub fn extract_plan(&self, text: &str, plan: &FieldPlan, run_id: String) -> Result<Extraction> {
        let preds = self.predictor.predict(text.as_bytes(), plan)?;
        let a = assemble(plan, text.as_bytes(), &preds);
        let data = to_canonical(a.data.as_ref().expect("assembled"));
        let mut warnings = plan.warnings.clone();
        warnings.extend(a.warnings);
        Ok(Extraction {
            output_hash: hex(&Sha256::digest(data.as_bytes())),
            data,
            provenance: a.provenance,
            warnings,
            missing_required: a.missing_required,
            run_id,
        })
    }
}
