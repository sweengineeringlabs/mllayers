use super::super::svc::StdAttenderSvc;
use attention_api::{AttenderBuilder, AttenderSvc, AttentionBlock, BuilderError};

pub(crate) struct StdAttenderBuilder<A> {
    attention_block: A,
}

impl<A: AttentionBlock> From<A> for StdAttenderBuilder<A> {
    fn from(attention_block: A) -> Self {
        Self { attention_block }
    }
}

impl<A: AttentionBlock> AttenderBuilder for StdAttenderBuilder<A> {
    type AttentionBlock = A;
    type WithAttentionBlock<T: AttentionBlock> = StdAttenderBuilder<T>;

    fn with_attention_block<T: AttentionBlock>(
        self,
        attention_block: T,
    ) -> Self::WithAttentionBlock<T> {
        StdAttenderBuilder { attention_block }
    }

    fn build(self) -> Result<impl AttenderSvc, BuilderError> {
        Ok(StdAttenderSvc::from(self.attention_block))
    }
}
