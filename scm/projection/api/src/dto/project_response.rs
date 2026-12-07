use mlautograd::Tensor;

/// Response DTO for [`crate::Projection::project`].
///
/// ```compile_fail,E0451
/// use projection_api::ProjectProjectionResponse;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = ProjectProjectionResponse { output: t };
/// ```
#[derive(Debug)]
pub struct ProjectProjectionResponse {
    output: Tensor,
}

impl ProjectProjectionResponse {
    /// Creates a new projection response.
    pub fn new(output: Tensor) -> Self {
        Self { output }
    }

    /// Returns a reference to the output tensor.
    pub fn output(&self) -> &Tensor {
        &self.output
    }
}
