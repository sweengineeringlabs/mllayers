use super::super::builder::StdAttenderBuilder;
use super::super::std_attention_block::StdAttentionBlock;
use attention_api::{AttenderBuilder, AttenderSvc, AttentionBlock};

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
