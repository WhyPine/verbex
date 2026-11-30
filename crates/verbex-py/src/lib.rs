use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use verbex_core::{Error, Extractor as CoreExtractor};

fn to_py(e: Error) -> PyErr {
    match e {
        Error::Model(m) => PyIOError::new_err(m),
        other => PyValueError::new_err(other.to_string()),
    }
}

/// Low-level extractor; use the `verbex.Extractor` Python wrapper instead.
#[pyclass(frozen)]
struct Extractor {
    inner: CoreExtractor,
}

#[pymethods]
impl Extractor {
    #[staticmethod]
    fn from_file(path: &str) -> PyResult<Self> {
        Ok(Extractor { inner: CoreExtractor::from_file(path).map_err(to_py)? })
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Ok(Extractor { inner: CoreExtractor::from_bytes(data).map_err(to_py)? })
    }

    #[getter]
    fn model_hash(&self) -> String {
        self.inner.model_hash()
    }

    /// Calibration scores per leaf as JSON (see Extractor::leaf_scores).
    fn leaf_scores_json(&self, py: Python<'_>, text: &str, schema_json: &str) -> PyResult<String> {
        let (t, s) = (text.to_owned(), schema_json.to_owned());
        py.allow_threads(|| {
            let schema: serde_json::Value =
                serde_json::from_str(&s).map_err(|e| verbex_core::Error::Schema(e.to_string()))?;
            self.inner.leaf_scores(&t, &schema).map(|v| v.to_string())
        })
        .map_err(to_py)
    }

    /// Returns (canonical data JSON, full result JSON). Releases the GIL.
    fn extract_json(&self, py: Python<'_>, text: &str, schema_json: &str) -> PyResult<(String, String)> {
        let (t, s) = (text.to_owned(), schema_json.to_owned());
        py.allow_threads(|| self.inner.extract(&t, &s).map(|r| (r.data.clone(), r.to_json()))).map_err(to_py)
    }
}

#[pyfunction]
fn random_model_bytes(seed: u64) -> Vec<u8> {
    verbex_core::testing::random_model_bytes(&verbex_core::Config::tiny(), seed)
}

#[pyfunction]
fn patch_starts(data: &[u8], p_max: usize) -> Vec<usize> {
    verbex_core::patch::patch_starts(data, p_max)
}

/// Compiles a schema (JSON text) and returns the leaf plan as JSON text.
#[pyfunction]
fn compile_plan(schema_json: &str) -> PyResult<String> {
    let plan = verbex_core::schema::compile_str(schema_json).map_err(to_py)?;
    Ok(verbex_core::schema::plan_json(&plan).to_string())
}

/// Tensor spec for a config given as JSON text ("base"/"tiny" also accepted).
#[pyfunction]
fn param_spec(config: &str) -> PyResult<String> {
    let c: verbex_core::Config = match config {
        "base" => verbex_core::Config::base(),
        "tiny" => verbex_core::Config::tiny(),
        s => serde_json::from_str(s).map_err(|e| PyValueError::new_err(e.to_string()))?,
    };
    let spec = verbex_core::model::param_spec(&c);
    Ok(serde_json::json!({"config": c, "spec": spec}).to_string())
}

/// Debug: integer activations per stage (see Model::trace).
#[pyfunction]
fn trace(model_bytes: &[u8], text: &str, query: &str) -> PyResult<String> {
    let m = verbex_core::Model::from_bytes(model_bytes).map_err(to_py)?;
    Ok(m.trace(text.as_bytes(), query.as_bytes()).to_string())
}

/// Canonical JSON of the value the engine would emit for `raw` text in the
/// first leaf of `schema_json` (None if it would be null). For calibration.
#[pyfunction]
fn normalize_leaf(schema_json: &str, path: &str, raw: &str) -> PyResult<Option<String>> {
    let plan = verbex_core::schema::compile_str(schema_json).map_err(to_py)?;
    let leaf = plan
        .leaves
        .iter()
        .find(|l| l.path_str == path)
        .ok_or_else(|| PyValueError::new_err(format!("no leaf {path}")))?;
    let pred = verbex_core::Prediction::Span { start: 0, end: raw.len() };
    Ok(verbex_core::assemble::emitted_value(leaf, &pred, raw.as_bytes()))
}

#[pymodule]
fn _verbex(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Extractor>()?;
    m.add_function(wrap_pyfunction!(trace, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_leaf, m)?)?;
    m.add_function(wrap_pyfunction!(compile_plan, m)?)?;
    m.add_function(wrap_pyfunction!(param_spec, m)?)?;
    m.add_function(wrap_pyfunction!(random_model_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(patch_starts, m)?)?;
    m.add("ENGINE_VERSION", verbex_core::ENGINE_VERSION)?;
    m.add("SEMANTICS_VERSION", verbex_core::store::SEMANTICS_VERSION)?;
    Ok(())
}
