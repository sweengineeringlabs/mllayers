use mlautograd::Tensor;
use mllayer_api::{ForwardLayerRequest, ForwardLayerResponse, Layer, LayerError};

/// Standard pure-Rust identity layer implementation.
#[derive(Default)]
pub(crate) struct StdLayer;

impl Layer for StdLayer {
    fn forward(&self, request: &ForwardLayerRequest<'_>) -> Result<ForwardLayerResponse, LayerError> {
        Ok(ForwardLayerResponse::new(request.input().clone()))
    }

    fn parameters(&self) -> Vec<&Tensor> {
        Vec::new()
    }
}
