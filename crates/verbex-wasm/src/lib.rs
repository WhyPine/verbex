//! JS API (built with `wasm-pack build crates/verbex-wasm --target web`):
//!
//! ```js
//! import init, { Extractor } from "verbex";
//! await init();
//! const ex = new Extractor(new Uint8Array(await (await fetch("verbex-base.vbx")).arrayBuffer()));
//! const result = JSON.parse(ex.extract(text, JSON.stringify(schema)));
//! ```
//!
//! The WASM build runs the same integer engine as native, so `output_hash`
//! matches native builds bit for bit (checked in CI).

use wasm_bindgen::prelude::*;
use verbex_core::Extractor as CoreExtractor;

#[wasm_bindgen]
pub struct Extractor {
    inner: CoreExtractor,
}

#[wasm_bindgen]
impl Extractor {
    #[wasm_bindgen(constructor)]
    pub fn new(model_bytes: &[u8]) -> Result<Extractor, JsError> {
        Ok(Extractor { inner: CoreExtractor::from_bytes(model_bytes).map_err(|e| JsError::new(&e.to_string()))? })
    }

    /// Returns the full result as a JSON string:
    /// `{data, provenance, warnings, missing_required, output_hash, run_id}`.
    pub fn extract(&self, text: &str, schema_json: &str) -> Result<String, JsError> {
        self.inner
            .extract(text, schema_json)
            .map(|r| r.to_json())
            .map_err(|e| JsError::new(&e.to_string()))
    }

    #[wasm_bindgen(getter, js_name = modelHash)]
    pub fn model_hash(&self) -> String {
        self.inner.model_hash()
    }
}

#[wasm_bindgen(js_name = engineVersion)]
pub fn engine_version() -> String {
    verbex_core::ENGINE_VERSION.to_string()
}
