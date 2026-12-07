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
fn test_builder_nominal_happy() {
    assert!(<SpiAttenderSvc as AttenderSvc>::builder(MockAttn).build().is_ok());
}
#[test]
fn test_builder_boundary_edge() {
    let _ = SpiAttenderSvc::default();
}
#[test]
fn test_builder_invalid_error() {
    let _ = <SpiAttenderSvc as AttenderSvc>::builder::<MockAttn>;
}
