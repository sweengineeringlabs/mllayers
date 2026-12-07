use attention_api::{
    AttentionBlock, AttentionError, StepAttentionBlockRequest, StepAttentionBlockResponse,
};
use mlautograd::Tensor;

struct E2eAttn;
impl AttentionBlock for E2eAttn {
    fn id(&self) -> &str { "e2e_full_gqa" }
    fn step(&self, r: &StepAttentionBlockRequest<'_>) -> Result<StepAttentionBlockResponse, AttentionError> {
        if r.input().numel() == 0 {
            return Err(AttentionError::InvalidConfig("empty".to_owned()));
        }
        Ok(StepAttentionBlockResponse::new(r.input().clone()))
    }
}

#[test]
fn test_step_nominal_happy() {
    let x = Tensor::randn([1, 4]);
    assert_eq!(E2eAttn.step(&StepAttentionBlockRequest::new(&x)).unwrap().output().shape(), &[1, 4]);
}
#[test]
fn test_step_boundary_edge() {
    let x = Tensor::zeros([1, 1]);
    assert_eq!(E2eAttn.step(&StepAttentionBlockRequest::new(&x)).unwrap().output().shape(), &[1, 1]);
}
#[test]
fn test_step_invalid_error() {
    let x = Tensor::zeros([0]);
    assert!(E2eAttn.step(&StepAttentionBlockRequest::new(&x)).is_err());
}
