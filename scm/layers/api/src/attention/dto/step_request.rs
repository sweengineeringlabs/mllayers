use mlautograd::Tensor;

/// Request DTO for [`crate::attention::AttentionBlock::step`].
///
/// ```compile_fail,E0451
/// use mllayer_api::attention::StepAttentionBlockRequest;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = StepAttentionBlockRequest { input: &t };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct StepAttentionBlockRequest<'a> {
    input: &'a Tensor,
}

impl<'a> StepAttentionBlockRequest<'a> {
    /// Creates a new autoregressive attention step request.
    pub fn new(input: &'a Tensor) -> Self {
        Self { input }
    }

    /// Returns the input hidden-state tensor.
    pub fn input(&self) -> &'a Tensor {
        self.input
    }
}
