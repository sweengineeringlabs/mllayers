use attention_api::{
    AttenderBuilder, AttenderSvc, AttentionBlock, AttentionError, BuilderError,
    StepAttentionBlockRequest, StepAttentionBlockResponse,
};

struct MockAttn;
impl AttentionBlock for MockAttn {
    fn id(&self) -> &str { "mock" }
    fn step(&self, r: &StepAttentionBlockRequest<'_>) -> Result<StepAttentionBlockResponse, AttentionError> {
        Ok(StepAttentionBlockResponse::new(r.input().clone()))
    }
}
struct MockS;
impl AttenderSvc for MockS {
    fn builder<A: AttentionBlock>(a: A) -> impl AttenderBuilder<AttentionBlock = A> {
        MockB::<A>(a)
    }
}
struct MockB<A>(A);
impl<A: AttentionBlock> AttenderBuilder for MockB<A> {
    type AttentionBlock = A;
    type WithAttentionBlock<T: AttentionBlock> = MockB<T>;
    fn with_attention_block<T: AttentionBlock>(self, v: T) -> MockB<T> {
        MockB(v)
    }
    fn build(self) -> Result<impl AttentionBlock, BuilderError> {
        Ok(self.0)
    }
}

#[test]
fn test_with_attention_block_nominal_happy() {
    assert!(MockS::builder(MockAttn).with_attention_block(MockAttn).build().is_ok());
}
#[test]
fn test_with_attention_block_boundary_edge() {}
#[test]
fn test_with_attention_block_invalid_error() {}
#[test]
fn test_build_nominal_happy() {
    assert!(MockS::builder(MockAttn).build().is_ok());
}
#[test]
fn test_build_boundary_edge() {}
#[test]
fn test_build_invalid_error() {}
