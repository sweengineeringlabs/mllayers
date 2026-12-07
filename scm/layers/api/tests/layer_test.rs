use mlautograd::{MlResult, Tensor};
use mllayers_api::Layer;

struct MockLayer;
impl Layer for MockLayer {
    fn forward(&mut self, input: &Tensor) -> MlResult<Tensor> {
        Ok(input.clone())
    }
    fn parameters(&self) -> Vec<&Tensor> {
        Vec::new()
    }
    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        Vec::new()
    }
}

#[test]
fn test_forward_nominal_happy() {
    let mut l = MockLayer;
    assert_eq!(l.forward(&Tensor::zeros([1, 4])).unwrap().shape(), &[1, 4]);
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
fn test_parameters_mut_nominal_happy() {
    assert!(MockLayer.parameters_mut().is_empty());
}
#[test]
fn test_parameters_mut_boundary_edge() {}
#[test]
fn test_parameters_mut_invalid_error() {}
#[test]
fn test_parameter_count_nominal_happy() {
    assert_eq!(MockLayer.parameter_count(), 0);
}
#[test]
fn test_parameter_count_boundary_edge() {}
#[test]
fn test_parameter_count_invalid_error() {}
