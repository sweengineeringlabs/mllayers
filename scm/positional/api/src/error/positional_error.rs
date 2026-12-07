use thiserror::Error;

/// Error type for PositionalEncoding operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PositionalError {
    #[error("invalid PositionalEncoding configuration: {0}")]
    InvalidConfig(String),
}
