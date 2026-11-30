//! Verbex: deterministic, integer-only, tokenizer-free text-to-JSON extraction.
//!
//! ```no_run
//! let ex = verbex_core::Extractor::from_file("verbex-base.vbx")?;
//! let out = ex.extract("Invoice #42, total $1,234.50", r#"{
//!   "type": "object",
//!   "properties": {"total": {"type": "number", "description": "Invoice total"}}
//! }"#)?;
//! println!("{}", out.data); // {"total":1234.5}
//! # Ok::<(), verbex_core::Error>(())
//! ```
//!
//! See `docs/DESIGN.md` for the guarantees and how each one is enforced.

pub mod assemble;
pub mod canonical;
pub mod error;
pub mod extractor;
pub mod hash;
pub mod model;
pub mod normalize;
pub mod par;
pub mod patch;
pub mod predict;
pub mod qmath;
pub mod schema;
pub mod store;
pub mod testing;
pub mod window;

pub use error::{Error, Result};
pub use extractor::{Extraction, Extractor, ENGINE_VERSION};
pub use model::{Config, Model};
pub use predict::{Prediction, Predictor};
