use thiserror::Error;

/// Error type for regularization operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RegularizationError {
    #[error("invalid regularization configuration: {0}")]
    InvalidConfig(String),
}
