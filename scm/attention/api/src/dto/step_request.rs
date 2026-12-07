use mlautograd::Tensor;

/// Request DTO for [`crate::AttentionBlock::step`].
///
/// ```compile_fail,E0451
/// use attention_api::StepAttentionBlockRequest;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = StepAttentionBlockRequest { input: &t };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct StepAttentionBlockRequest<'a> {
    input: &'a Tensor,
}

impl<'a> StepAttentionBlockRequest<'a> {
    pub fn new(input: &'a Tensor) -> Self { Self { input } }
    pub fn input(&self) -> &'a Tensor { self.input }
}
