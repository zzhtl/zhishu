use serde::Serialize;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Invalid(String),
    #[error("Experience not found: {0}")]
    NotFound(String),
    #[error("Revision conflict: expected {expected}, current {current}")]
    Conflict { expected: u64, current: u64 },
    #[error("Model is unavailable: {0}; run `zhishu init` or import an offline model")]
    ModelUnavailable(String),
    #[error("{0}")]
    ModelMismatch(String),
    #[error("{0}")]
    Unavailable(String),
    #[error(transparent)]
    Database(#[from] rusqlite::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    Internal(String),
    #[error("{0}")]
    Remote(ApiError),
}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct ApiError {
    pub code: String,
    pub message: String,
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(formatter, "{}: {}", self.code, self.message) }
}

impl From<Error> for ApiError {
    fn from(error: Error) -> Self {
        let code = match &error {
            Error::Remote(error) => return error.clone(),
            Error::Invalid(_) | Error::Json(_) => "invalid_input",
            Error::NotFound(_) => "not_found",
            Error::Conflict { .. } => "revision_conflict",
            Error::ModelUnavailable(_) => "model_unavailable",
            Error::ModelMismatch(_) => "model_mismatch",
            Error::Unavailable(_) => "unavailable",
            Error::Database(_) => "database_error",
            Error::Io(_) => "io_error",
            Error::Internal(_) => "internal_error",
        };
        Self { code: code.into(), message: error.to_string() }
    }
}
