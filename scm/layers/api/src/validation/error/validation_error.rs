use mlautograd::MlError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ValidationError {
    #[error("validation failed: {0}")]
    Ml(#[from] MlError),
}
