use thiserror::Error;

/// Error type for FfnBlockalization operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum FfnError {
    #[error("invalid FfnBlockalization configuration: {0}")]
    InvalidConfig(String),
}
