use mlautograd::Tensor;

/// Request DTO for [`crate::ffn_block::forward`].
///
/// ```compile_fail,E0451
/// use ffn_api::ForwardFfnBlockRequest;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = ForwardFfnBlockRequest { input: &t };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct ForwardFfnBlockRequest<'a> {
    input: &'a Tensor,
}

impl<'a> ForwardFfnBlockRequest<'a> {
    /// Creates a new FfnBlockalization request.
    pub fn new(input: &'a Tensor) -> Self {
        Self { input }
    }

    /// Returns the input tensor.
    pub fn input(&self) -> &'a Tensor {
        self.input
    }
}
