use crate::{ForwardLayerRequest, ForwardLayerResponse, LayerError};
use mlautograd::Tensor;

/// Core neural network layer contract.
pub trait Layer {
    /// Runs a forward pass for the given request.
    fn forward(&self, request: &ForwardLayerRequest<'_>)
        -> Result<ForwardLayerResponse, LayerError>;

    /// Returns immutable references to all trainable parameter tensors.
    fn parameters(&self) -> Vec<&Tensor>;

    /// Returns the total number of scalar parameters in this layer.
    fn parameter_count(&self) -> usize {
        self.parameters().iter().map(|p| p.numel()).sum()
    }
}
