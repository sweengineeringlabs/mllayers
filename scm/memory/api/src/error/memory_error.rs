use thiserror::Error;

/// Error type for external memory store operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MemoryError {
    #[error("invalid memory store configuration: {0}")]
    InvalidConfig(String),
}
