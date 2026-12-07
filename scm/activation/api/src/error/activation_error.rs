use thiserror::Error;

/// Error type for activation operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ActivationError {
    #[error("invalid activation configuration: {0}")]
    InvalidConfig(String),
}
