use thiserror::Error;

/// Error type for projection operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ProjectionError {
    #[error("invalid projection configuration: {0}")]
    InvalidConfig(String),
}
