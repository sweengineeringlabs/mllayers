use thiserror::Error;

/// Error type for state cache operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum StateCacheError {
    #[error("invalid KV cache strategy configuration: {0}")]
    InvalidConfig(String),
}
