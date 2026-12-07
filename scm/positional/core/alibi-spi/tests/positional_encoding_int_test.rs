use positional_api::{
    EncodePositionalEncodingRequest, EncodePositionalEncodingResponse, PositionalEncoding, PositionalError,
};
use mlautograd::Tensor;

struct E2eAct;
impl PositionalEncoding for E2eAct {
    fn id(&self) -> &str { "e2e_gelu" }
    fn encode(&self, r: &EncodePositionalEncodingRequest<'_>) -> Result<EncodePositionalEncodingResponse, PositionalError> {
        if r.input().numel() == 0 {
            return Err(PositionalError::InvalidConfig("empty".to_owned()));
        }
        Ok(EncodePositionalEncodingResponse::new(r.input().clone()))
    }
}

#[test]
fn test_encode_nominal_happy() {
    let x = Tensor::zeros([1, 4]);
    assert_eq!(E2eAct.encode(&EncodePositionalEncodingRequest::new(&x)).unwrap().output().shape(), &[1, 4]);
}
#[test]
fn test_encode_boundary_edge() {
    let x = Tensor::zeros([1, 1]);
    assert_eq!(E2eAct.encode(&EncodePositionalEncodingRequest::new(&x)).unwrap().output().shape(), &[1, 1]);
}
#[test]
fn test_encode_invalid_error() {
    let x = Tensor::zeros([0]);
    assert!(E2eAct.encode(&EncodePositionalEncodingRequest::new(&x)).is_err());
}
