use mlautograd::Tensor;

/// Response DTO for [`crate::Regularizer::regularize`].
///
/// ```compile_fail,E0451
/// use regularization_api::RegularizeRegularizerResponse;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = RegularizeRegularizerResponse { output: t };
/// ```
#[derive(Debug)]
pub struct RegularizeRegularizerResponse {
    output: Tensor,
}

impl RegularizeRegularizerResponse {
    /// Creates a new regularization response.
    pub fn new(output: Tensor) -> Self {
        Self { output }
    }

    /// Returns a reference to the output tensor.
    pub fn output(&self) -> &Tensor {
        &self.output
    }
}
