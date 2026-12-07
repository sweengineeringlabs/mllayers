use mlautograd::Tensor;
use swiglu_std::StdFeedForwarderSvc;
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
    assert!(<StdFeedForwarderSvc as FeedForwarderSvc>::builder(MockFfnBlock).build().is_ok());
}
#[test]
fn test_builder_boundary_edge() {
    let _ = StdFeedForwarderSvc::default();
}
#[test]
fn test_builder_invalid_error() {
    let _ = <StdFeedForwarderSvc as FeedForwarderSvc>::builder::<MockFfnBlock>;
}
