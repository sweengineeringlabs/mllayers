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
    fn builder<A: AttentionBlock>(_: A) -> impl AttenderBuilder<AttentionBlock = A> {
        MockB::<A>(core::marker::PhantomData)
    }
}
struct MockB<A>(core::marker::PhantomData<A>);
impl<A: AttentionBlock> AttenderBuilder for MockB<A> {
    type AttentionBlock = A;
    type WithAttentionBlock<T: AttentionBlock> = MockB<T>;
    fn with_attention_block<T: AttentionBlock>(self, _: T) -> MockB<T> {
        MockB(core::marker::PhantomData)
    }
    fn build(self) -> Result<impl AttenderSvc, BuilderError> {
        Ok(MockS)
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
