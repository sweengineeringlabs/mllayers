use crate::{ActivateActivationRequest, ActivateActivationResponse, ActivationError};

/// Swappable activation contract (`SiLU`, `GELU`, `ReLU`, `Sigmoid`, `Tanh`).
pub trait Activation: Send + Sync {
    /// Returns the unique identifier for this activation function.
    fn id(&self) -> &str;

    /// Applies the activation function to the input tensor.
    fn activate(
        &self,
        request: &ActivateActivationRequest<'_>,
    ) -> Result<ActivateActivationResponse, ActivationError>;
}
