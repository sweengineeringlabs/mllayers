use mlautograd::Tensor;

/// Response DTO for [`crate::Activation::activate`].
///
/// ```compile_fail,E0451
/// use activation_api::ActivateActivationResponse;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = ActivateActivationResponse { output: t };
/// ```
#[derive(Debug)]
pub struct ActivateActivationResponse {
    output: Tensor,
}

impl ActivateActivationResponse {
    /// Creates a new activation response.
    pub fn new(output: Tensor) -> Self {
        Self { output }
    }

    /// Returns a reference to the output tensor.
    pub fn output(&self) -> &Tensor {
        &self.output
    }
}
