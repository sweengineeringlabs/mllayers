use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum AttentionError {
    #[error("invalid attention configuration: {0}")]
    InvalidConfig(String),
}
