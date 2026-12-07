use mlautograd::Tensor;

/// Response DTO for [`crate::Norm::normalize`].
///
/// ```compile_fail,E0451
/// use normalization_api::NormalizeNormResponse;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = NormalizeNormResponse { output: t };
/// ```
#[derive(Debug)]
pub struct NormalizeNormResponse {
    output: Tensor,
}

impl NormalizeNormResponse {
    /// Creates a new normalization response.
    pub fn new(output: Tensor) -> Self {
        Self { output }
    }

    /// Returns a reference to the output tensor.
    pub fn output(&self) -> &Tensor {
        &self.output
    }
}
