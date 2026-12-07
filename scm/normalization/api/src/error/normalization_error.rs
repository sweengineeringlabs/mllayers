use thiserror::Error;

/// Error type for normalization operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum NormalizationError {
    #[error("invalid normalization configuration: {0}")]
    InvalidConfig(String),
}
