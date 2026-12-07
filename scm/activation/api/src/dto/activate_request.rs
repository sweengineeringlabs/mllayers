use mlautograd::Tensor;

/// Request DTO for [`crate::Activation::activate`].
///
/// ```compile_fail,E0451
/// use activation_api::ActivateActivationRequest;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = ActivateActivationRequest { input: &t };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct ActivateActivationRequest<'a> {
    input: &'a Tensor,
}

impl<'a> ActivateActivationRequest<'a> {
    /// Creates a new activation request.
    pub fn new(input: &'a Tensor) -> Self {
        Self { input }
    }

    /// Returns the input tensor.
    pub fn input(&self) -> &'a Tensor {
        self.input
    }
}
