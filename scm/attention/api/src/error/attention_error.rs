use thiserror::Error;

/// Error type for attention operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum AttentionError {
    #[error("invalid attention configuration: {0}")]
    InvalidConfig(String),
}
