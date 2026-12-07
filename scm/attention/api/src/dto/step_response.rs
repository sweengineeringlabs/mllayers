use mlautograd::Tensor;

/// Response DTO for [`crate::AttentionBlock::step`].
///
/// ```compile_fail,E0451
/// use attention_api::StepAttentionBlockResponse;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = StepAttentionBlockResponse { output: t };
/// ```
#[derive(Debug)]
pub struct StepAttentionBlockResponse {
    output: Tensor,
}

impl StepAttentionBlockResponse {
    pub fn new(output: Tensor) -> Self { Self { output } }
    pub fn output(&self) -> &Tensor { &self.output }
}
