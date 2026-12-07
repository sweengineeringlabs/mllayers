use mlautograd::Tensor;

/// Response DTO for [`crate::attention::AttentionBlock::step`].
///
/// ```compile_fail,E0451
/// use mllayer_api::attention::StepAttentionBlockResponse;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = StepAttentionBlockResponse { output: t };
/// ```
#[derive(Debug)]
pub struct StepAttentionBlockResponse {
    output: Tensor,
}

impl StepAttentionBlockResponse {
    /// Creates a new attention step response.
    pub fn new(output: Tensor) -> Self {
        Self { output }
    }

    /// Returns a reference to the output tensor.
    pub fn output(&self) -> &Tensor {
        &self.output
    }
}
