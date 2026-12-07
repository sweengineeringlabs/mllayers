use attention_api::{
    AttentionBlock, AttentionError, StepAttentionBlockRequest, StepAttentionBlockResponse,
};
use mlautograd::Tensor;

struct MockAttn;
impl AttentionBlock for MockAttn {
    fn id(&self) -> &str { "mock_attn" }
    fn step(&self, r: &StepAttentionBlockRequest<'_>) -> Result<StepAttentionBlockResponse, AttentionError> {
        Ok(StepAttentionBlockResponse::new(r.input().clone()))
    }
}

#[test]
fn test_id_nominal_happy() { assert_eq!(MockAttn.id(), "mock_attn"); }
#[test]
fn test_id_boundary_edge() {}
#[test]
fn test_id_invalid_error() {}
#[test]
fn test_step_nominal_happy() {
    let x = Tensor::randn([1, 4]);
    assert_eq!(MockAttn.step(&StepAttentionBlockRequest::new(&x)).unwrap().output().shape(), &[1, 4]);
}
#[test]
fn test_step_boundary_edge() {}
#[test]
fn test_step_invalid_error() {}
