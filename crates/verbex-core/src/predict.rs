use crate::error::Result;
use crate::schema::FieldPlan;

/// What the model may say about a leaf. There is no variant that carries text,
/// which is what makes fabricated values impossible (DESIGN.md G1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Prediction {
    Null,
    /// Byte range `[start, end)` into the input.
    Span { start: usize, end: usize },
    /// Index into `LeafKind::candidates()`.
    Choice(usize),
}

/// Anything that maps (text, plan) to one prediction per leaf, in plan order.
/// Implemented by the neural `Model`; tests use oracle predictors.
pub trait Predictor {
    fn predict(&self, text: &[u8], plan: &FieldPlan) -> Result<Vec<Prediction>>;
    /// SHA-256 identifying the predictor (the model file hash).
    fn fingerprint(&self) -> [u8; 32];
}
