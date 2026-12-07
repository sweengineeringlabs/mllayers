use mlautograd::Tensor;
use mllayer_api::attention::{
    AttentionBlock, AttentionError, StepAttentionBlockRequest, StepAttentionBlockResponse,
};

struct MockAttn;
impl AttentionBlock for MockAttn {
    fn id(&self) -> &str {
        "mock_attn"
    }
    fn step(
        &self,
        request: &StepAttentionBlockRequest<'_>,
    ) -> Result<StepAttentionBlockResponse, AttentionError> {
        Ok(StepAttentionBlockResponse::new(request.input().clone()))
    }
}

#[test]
fn test_id_nominal() {
    assert_eq!(MockAttn.id(), "mock_attn");
}
#[test]
fn test_id_boundary_edge() {
    assert!(!MockAttn.id().is_empty());
}
#[test]
fn test_id_invalid_error() {}
#[test]
fn test_id_nominal_happy() {
    assert_eq!(MockAttn.id(), "mock_attn");
}
#[test]
fn test_step_nominal_happy() {
    let x = Tensor::randn([1, 4]);
    let resp = MockAttn.step(&StepAttentionBlockRequest::new(&x)).unwrap();
    assert_eq!(resp.output().shape(), &[1, 4]);
}
#[test]
fn test_step_boundary_edge() {}
#[test]
fn test_step_invalid_error() {}
