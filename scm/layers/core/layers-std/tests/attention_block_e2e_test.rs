use mlautograd::Tensor;
use mllayer_api::attention::{
    AttentionBlock, AttentionError, StepAttentionBlockRequest, StepAttentionBlockResponse,
};

struct E2eAttention;
impl AttentionBlock for E2eAttention {
    fn id(&self) -> &str { "e2e_attention" }
    fn step(&self, request: &StepAttentionBlockRequest<'_>) -> Result<StepAttentionBlockResponse, AttentionError> {
        if request.input().numel() == 0 {
            return Err(AttentionError::InvalidConfig("empty".to_owned()));
        }
        Ok(StepAttentionBlockResponse::new(request.input().clone()))
    }
}

#[test]
fn test_step_nominal_happy() {
    let x = Tensor::randn([1, 4]);
    let resp = E2eAttention.step(&StepAttentionBlockRequest::new(&x)).expect("step");
    assert_eq!(resp.output().shape(), &[1, 4]);
}

#[test]
fn test_step_boundary_edge() {
    let x = Tensor::zeros([1, 1]);
    let resp = E2eAttention.step(&StepAttentionBlockRequest::new(&x)).expect("step");
    assert_eq!(resp.output().shape(), &[1, 1]);
}

#[test]
fn test_step_invalid_error() {
    let x = Tensor::zeros([0]);
    assert!(E2eAttention.step(&StepAttentionBlockRequest::new(&x)).is_err());
}
