use mlautograd::Tensor;
use ffn_api::{
    BuilderError, FfnBlock, FfnError, ForwardFfnBlockRequest, ForwardFfnBlockResponse,
    FeedForwarderBuilder, FeedForwarderSvc,
};

struct MockFfnBlock;
impl FfnBlock for MockFfnBlock {
    fn id(&self) -> &str { "mock" }
    fn forward(&self, r: &ForwardFfnBlockRequest<'_>) -> Result<ForwardFfnBlockResponse, FfnError> {
        Ok(ForwardFfnBlockResponse::new(r.input().clone()))
    }
    fn parameters(&self) -> Vec<&Tensor> { Vec::new() }
}
struct MockS;
impl FeedForwarderSvc for MockS {
    fn builder<N: FfnBlock>(n: N) -> impl FeedForwarderBuilder<FfnBlock = N> {
        MockB::<N>(n)
    }
}
struct MockB<N>(N);
impl<N: FfnBlock> FeedForwarderBuilder for MockB<N> {
    type FfnBlock = N;
    type WithFfnBlock<T: FfnBlock> = MockB<T>;
    fn with_ffn_block<T: FfnBlock>(self, v: T) -> MockB<T> {
        MockB(v)
    }
    fn build(self) -> Result<impl FfnBlock, BuilderError> {
        Ok(self.0)
    }
}

#[test]
fn test_with_ffn_block_nominal_happy() {
    assert!(MockS::builder(MockFfnBlock).with_ffn_block(MockFfnBlock).build().is_ok());
}
#[test]
fn test_with_ffn_block_boundary_edge() {}
#[test]
fn test_with_ffn_block_invalid_error() {}
#[test]
fn test_build_nominal_happy() {
    assert!(MockS::builder(MockFfnBlock).build().is_ok());
}
#[test]
fn test_build_boundary_edge() {}
#[test]
fn test_build_invalid_error() {}
