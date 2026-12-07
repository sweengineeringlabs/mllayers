use super::super::builder::StdAttenderBuilder;
use super::super::std_attention_block::StdAttentionBlock;
use attention_api::{
    AttenderBuilder, AttenderSvc, AttentionBlock, AttentionError, StepAttentionBlockRequest,
    StepAttentionBlockResponse,
};

/// Standard FullGqaAttention service entrypoint.
pub struct StdAttenderSvc<A = ()> {
    _attention_block: A,
    _default: StdAttentionBlock,
}

impl<A> From<A> for StdAttenderSvc<A> {
    fn from(attention_block: A) -> Self {
        Self {
            _attention_block: attention_block,
            _default: StdAttentionBlock::default(),
        }
    }
}

impl Default for StdAttenderSvc<()> {
    fn default() -> Self {
        Self {
            _attention_block: (),
            _default: StdAttentionBlock::default(),
        }
    }
}

impl<A> AttenderSvc for StdAttenderSvc<A> {
    fn builder<T: AttentionBlock>(attention_block: T) -> impl AttenderBuilder<AttentionBlock = T> {
        StdAttenderBuilder::from(attention_block)
    }
}

impl AttentionBlock for StdAttenderSvc<()> {
    fn id(&self) -> &str {
        self._default.id()
    }

    fn step(
        &self,
        request: &StepAttentionBlockRequest<'_>,
    ) -> Result<StepAttentionBlockResponse, AttentionError> {
        self._default.step(request)
    }
}
