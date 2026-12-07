use mlautograd::Tensor;

/// Request DTO for [`crate::Layer::forward`].
///
/// ```compile_fail,E0451
/// use mllayer_api::ForwardLayerRequest;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = ForwardLayerRequest { input: &t };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct ForwardLayerRequest<'a> {
    input: &'a Tensor,
}

impl<'a> ForwardLayerRequest<'a> {
    /// Creates a new forward pass request.
    pub fn new(input: &'a Tensor) -> Self {
        Self { input }
    }

    /// Returns the input tensor.
    pub fn input(&self) -> &'a Tensor {
        self.input
    }
}
