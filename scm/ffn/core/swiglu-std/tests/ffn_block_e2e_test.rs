use mlautograd::Tensor;
use ffn_api::{FfnBlock, FfnError, ForwardFfnBlockRequest, ForwardFfnBlockResponse};

struct E2eFfnBlock;
impl FfnBlock for E2eFfnBlock {
    fn id(&self) -> &str { "e2e_layer_FfnBlock" }
    fn forward(&self, r: &ForwardFfnBlockRequest<'_>) -> Result<ForwardFfnBlockResponse, FfnError> {
        if r.input().numel() == 0 {
            return Err(FfnError::InvalidConfig("empty".to_owned()));
        }
        Ok(ForwardFfnBlockResponse::new(r.input().clone()))
    }
    fn parameters(&self) -> Vec<&Tensor> { Vec::new() }
}

#[test]
fn test_forward_nominal_happy() {
    let x = Tensor::zeros([1, 4]);
    assert_eq!(E2eFfnBlock.forward(&ForwardFfnBlockRequest::new(&x)).unwrap().output().shape(), &[1, 4]);
}
#[test]
fn test_forward_boundary_edge() {
    let x = Tensor::zeros([1, 1]);
    assert_eq!(E2eFfnBlock.forward(&ForwardFfnBlockRequest::new(&x)).unwrap().output().shape(), &[1, 1]);
}
#[test]
fn test_forward_invalid_error() {
    let x = Tensor::zeros([0]);
    assert!(E2eFfnBlock.forward(&ForwardFfnBlockRequest::new(&x)).is_err());
}
