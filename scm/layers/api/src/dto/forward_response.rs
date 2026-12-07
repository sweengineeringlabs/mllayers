use mlautograd::Tensor;

/// Response DTO for [`crate::Layer::forward`].
///
/// ```compile_fail,E0451
/// use mllayer_api::ForwardLayerResponse;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = ForwardLayerResponse { output: t };
/// ```
#[derive(Debug)]
pub struct ForwardLayerResponse {
    output: Tensor,
}

impl ForwardLayerResponse {
    /// Creates a new forward pass response.
    pub fn new(output: Tensor) -> Self {
        Self { output }
    }

    /// Returns a reference to the output tensor.
    pub fn output(&self) -> &Tensor {
        &self.output
    }
}
