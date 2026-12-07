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
fn test_with_ffn_block_nominal_happy() {
    assert!(<StdFeedForwarderSvc as FeedForwarderSvc>::builder(MockFfnBlock).with_ffn_block(MockFfnBlock).build().is_ok());
}
#[test]
fn test_with_ffn_block_boundary_edge() {}
#[test]
fn test_with_ffn_block_invalid_error() {}
#[test]
fn test_build_nominal_happy() {
    assert!(<StdFeedForwarderSvc as FeedForwarderSvc>::builder(MockFfnBlock).build().is_ok());
}
#[test]
fn test_build_boundary_edge() {}
#[test]
fn test_build_invalid_error() {}
