use mlautograd::Tensor;

/// Response DTO for [`crate::ffn_block::forward`].
///
/// ```compile_fail,E0451
/// use ffn_api::ForwardFfnBlockResponse;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = ForwardFfnBlockResponse { output: t };
/// ```
#[derive(Debug)]
pub struct ForwardFfnBlockResponse {
    output: Tensor,
}

impl ForwardFfnBlockResponse {
    /// Creates a new FfnBlockalization response.
    pub fn new(output: Tensor) -> Self {
        Self { output }
    }

    /// Returns a reference to the output tensor.
    pub fn output(&self) -> &Tensor {
        &self.output
    }
}
