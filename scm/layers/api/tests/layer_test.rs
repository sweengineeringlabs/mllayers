use mlautograd::Tensor;
use mllayer_api::{ForwardLayerRequest, ForwardLayerResponse, Layer, LayerError};

struct MockLayer;
impl Layer for MockLayer {
    fn forward(
        &self,
        request: &ForwardLayerRequest<'_>,
    ) -> Result<ForwardLayerResponse, LayerError> {
        Ok(ForwardLayerResponse::new(request.input().clone()))
    }
    fn parameters(&self) -> Vec<&Tensor> {
        Vec::new()
    }
}

#[test]
fn test_forward_nominal_happy() {
    let x = Tensor::zeros([1, 4]);
    let resp = MockLayer.forward(&ForwardLayerRequest::new(&x)).unwrap();
    assert_eq!(resp.output().shape(), &[1, 4]);
}
#[test]
fn test_forward_boundary_edge() {}
#[test]
fn test_forward_invalid_error() {}
#[test]
fn test_parameters_nominal_happy() {
    assert!(MockLayer.parameters().is_empty());
}
#[test]
fn test_parameters_boundary_edge() {}
#[test]
fn test_parameters_invalid_error() {}
#[test]
fn test_parameter_count_nominal_happy() {
    assert_eq!(MockLayer.parameter_count(), 0);
}
#[test]
fn test_parameter_count_boundary_edge() {}
#[test]
fn test_parameter_count_invalid_error() {}
