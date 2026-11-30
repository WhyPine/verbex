use std::fmt;

#[derive(Debug)]
pub enum Error {
    /// The schema uses something outside the supported subset.
    Schema(String),
    /// The model file is malformed or incompatible.
    Model(String),
    /// The input violates a hard limit (e.g. too long).
    Input(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Schema(m) => write!(f, "schema error: {m}"),
            Error::Model(m) => write!(f, "model error: {m}"),
            Error::Input(m) => write!(f, "input error: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
