use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum StateCacheError {
    #[error("invalid KV cache strategy configuration: {0}")]
    InvalidConfig(String),
}
