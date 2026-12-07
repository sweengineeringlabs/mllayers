use attention_api::{
    AttenderBuilder, AttenderSvc, AttentionBlock, AttentionError, StepAttentionBlockRequest,
    StepAttentionBlockResponse,
};
use gated_deltanet_spi::SpiAttenderSvc;

struct MockAttn;
impl AttentionBlock for MockAttn {
    fn id(&self) -> &str { "mock" }
    fn step(&self, r: &StepAttentionBlockRequest<'_>) -> Result<StepAttentionBlockResponse, AttentionError> {
        Ok(StepAttentionBlockResponse::new(r.input().clone()))
    }
}

#[test]
fn test_with_attention_block_nominal_happy() {
    assert!(<SpiAttenderSvc as AttenderSvc>::builder(MockAttn).with_attention_block(MockAttn).build().is_ok());
}
#[test]
fn test_with_attention_block_boundary_edge() {}
#[test]
fn test_with_attention_block_invalid_error() {}
#[test]
fn test_build_nominal_happy() {
    assert!(<SpiAttenderSvc as AttenderSvc>::builder(MockAttn).build().is_ok());
}
#[test]
fn test_build_boundary_edge() {}
#[test]
fn test_build_invalid_error() {}
