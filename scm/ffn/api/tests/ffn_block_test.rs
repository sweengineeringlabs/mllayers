use mlautograd::Tensor;
use ffn_api::{FfnBlock, FfnError, ForwardFfnBlockRequest, ForwardFfnBlockResponse};

struct MockFfnBlock;
impl FfnBlock for MockFfnBlock {
    fn id(&self) -> &str { "mock_FfnBlock" }
    fn forward(&self, r: &ForwardFfnBlockRequest<'_>) -> Result<ForwardFfnBlockResponse, FfnError> {
        Ok(ForwardFfnBlockResponse::new(r.input().clone()))
    }
    fn parameters(&self) -> Vec<&Tensor> { Vec::new() }
}

#[test]
fn test_id_nominal_happy() { assert_eq!(MockFfnBlock.id(), "mock_FfnBlock"); }
#[test]
fn test_id_boundary_edge() {}
#[test]
fn test_id_invalid_error() {}
#[test]
fn test_forward_nominal_happy() {
    let x = Tensor::zeros([1, 4]);
    assert_eq!(MockFfnBlock.forward(&ForwardFfnBlockRequest::new(&x)).unwrap().output().shape(), &[1, 4]);
}
#[test]
fn test_forward_boundary_edge() {}
#[test]
fn test_forward_invalid_error() {}
#[test]
fn test_parameters_nominal_happy() { assert!(MockFfnBlock.parameters().is_empty()); }
#[test]
fn test_parameters_boundary_edge() {}
#[test]
fn test_parameters_invalid_error() {}
