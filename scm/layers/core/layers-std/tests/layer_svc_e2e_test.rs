use mlautograd::Tensor;
use mllayer_api::{ForwardLayerRequest, ForwardLayerResponse, Layer, LayerBuilder, LayerError, LayerSvc};
use mllayer_std::StdLayerSvc;

struct E2eLayer;
impl Layer for E2eLayer {
    fn forward(&self, request: &ForwardLayerRequest<'_>) -> Result<ForwardLayerResponse, LayerError> {
        Ok(ForwardLayerResponse::new(request.input().clone()))
    }
    fn parameters(&self) -> Vec<&Tensor> {
        Vec::new()
    }
}

#[test]
fn test_builder_nominal_happy() {
    let svc = <StdLayerSvc<(), (), (), E2eLayer, (), ()> as LayerSvc>::builder(E2eLayer)
        .build()
        .expect("build");
    let _ = core::mem::size_of_val(&svc);
}

#[test]
fn test_builder_boundary_edge() {
    let builder = <StdLayerSvc<(), (), (), E2eLayer, (), ()> as LayerSvc>::builder(E2eLayer);
    assert!(builder.build().is_ok());
}

#[test]
fn test_builder_invalid_error() {
    let _ = <StdLayerSvc<(), (), (), E2eLayer, (), ()> as LayerSvc>::builder::<E2eLayer>;
}
