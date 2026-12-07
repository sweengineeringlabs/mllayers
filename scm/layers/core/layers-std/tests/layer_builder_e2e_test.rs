use mlautograd::Tensor;
use mllayer_api::{ForwardLayerRequest, ForwardLayerResponse, Layer, LayerBuilder, LayerError, LayerSvc};
use mllayer_std::StdLayerSvc;

struct MockLayer;
impl Layer for MockLayer {
    fn forward(&self, request: &ForwardLayerRequest<'_>) -> Result<ForwardLayerResponse, LayerError> {
        Ok(ForwardLayerResponse::new(request.input().clone()))
    }
    fn parameters(&self) -> Vec<&Tensor> {
        Vec::new()
    }
}

#[test]
fn test_with_layer_nominal_happy() {
    assert!(<StdLayerSvc>::builder(MockLayer).with_layer(MockLayer).build().is_ok());
}
#[test]
fn test_with_layer_boundary_edge() {}
#[test]
fn test_with_layer_invalid_error() {}

#[test]
fn test_build_nominal_happy() {
    assert!(<StdLayerSvc>::builder(MockLayer).build().is_ok());
}
#[test]
fn test_build_boundary_edge() {}
#[test]
fn test_build_invalid_error() {}
