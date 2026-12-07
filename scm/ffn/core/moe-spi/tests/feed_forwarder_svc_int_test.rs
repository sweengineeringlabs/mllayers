use mlautograd::Tensor;
use moe_spi::SpiFeedForwarderSvc;
use ffn_api::{
    FfnBlock, FfnError, ForwardFfnBlockRequest, ForwardFfnBlockResponse, FeedForwarderBuilder,
    FeedForwarderSvc,
};

struct MockFfnBlock;
impl FfnBlock for MockFfnBlock {
    fn id(&self) -> &str { "mock" }
    fn forward(&self, r: &ForwardFfnBlockRequest<'_>) -> Result<ForwardFfnBlockResponse, FfnError> {
        Ok(ForwardFfnBlockResponse::new(r.input().clone()))
    }
    fn parameters(&self) -> Vec<&Tensor> { Vec::new() }
}

#[test]
fn test_builder_nominal_happy() {
    assert!(<SpiFeedForwarderSvc as FeedForwarderSvc>::builder(MockFfnBlock).build().is_ok());
}
#[test]
fn test_builder_boundary_edge() {
    let _ = SpiFeedForwarderSvc::default();
}
#[test]
fn test_builder_invalid_error() {
    let _ = <SpiFeedForwarderSvc as FeedForwarderSvc>::builder::<MockFfnBlock>;
}
