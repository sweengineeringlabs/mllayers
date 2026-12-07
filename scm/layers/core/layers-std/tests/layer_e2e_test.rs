use mlautograd::Tensor;
use mllayer_api::{ForwardLayerRequest, ForwardLayerResponse, Layer, LayerBuilder, LayerError, LayerSvc};
use mllayer_std::StdLayerSvc;

struct E2eLayer;
impl Layer for E2eLayer {
    fn forward(&self, request: &ForwardLayerRequest<'_>) -> Result<ForwardLayerResponse, LayerError> {
        if request.input().numel() == 0 {
            return Err(LayerError::InvalidConfig("empty tensor".to_owned()));
        }
        Ok(ForwardLayerResponse::new(request.input().clone()))
    }
    fn parameters(&self) -> Vec<&Tensor> {
        Vec::new()
    }
}

#[test]
fn test_forward_nominal_happy() {
    let _svc = <StdLayerSvc<(), (), (), E2eLayer, (), ()> as LayerSvc>::builder(E2eLayer)
        .build()
        .expect("build");
    let x = Tensor::zeros([2, 4]);
    let out = E2eLayer.forward(&ForwardLayerRequest::new(&x)).expect("forward");
    assert_eq!(out.output().shape(), &[2, 4]);
}

#[test]
fn test_forward_boundary_edge() {
    let x = Tensor::zeros([1, 1]);
    let out = E2eLayer.forward(&ForwardLayerRequest::new(&x)).expect("forward");
    assert_eq!(out.output().shape(), &[1, 1]);
}

#[test]
fn test_forward_invalid_error() {
    let x = Tensor::zeros([0]);
    assert!(E2eLayer.forward(&ForwardLayerRequest::new(&x)).is_err());
}
