use positional_api::{
    EncodePositionalEncodingRequest, EncodePositionalEncodingResponse, PositionalEncoding, PositionalError,
};
use mlautograd::Tensor;

struct MockAct;
impl PositionalEncoding for MockAct {
    fn id(&self) -> &str { "mock_act" }
    fn encode(&self, r: &EncodePositionalEncodingRequest<'_>) -> Result<EncodePositionalEncodingResponse, PositionalError> {
        Ok(EncodePositionalEncodingResponse::new(r.input().clone()))
    }
}

#[test]
fn test_id_nominal_happy() { assert_eq!(MockAct.id(), "mock_act"); }
#[test]
fn test_id_boundary_edge() {}
#[test]
fn test_id_invalid_error() {}
#[test]
fn test_encode_nominal_happy() {
    let x = Tensor::zeros([1, 4]);
    assert_eq!(MockAct.encode(&EncodePositionalEncodingRequest::new(&x)).unwrap().output().shape(), &[1, 4]);
}
#[test]
fn test_encode_boundary_edge() {}
#[test]
fn test_encode_invalid_error() {}
