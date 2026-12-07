use attention_api::{AttenderBuilder, AttentionBlock, BuilderError};

pub(crate) struct SpiAttenderBuilder<A> {
    attention_block: A,
}

impl<A: AttentionBlock> From<A> for SpiAttenderBuilder<A> {
    fn from(attention_block: A) -> Self {
        Self { attention_block }
    }
}

impl<A: AttentionBlock> AttenderBuilder for SpiAttenderBuilder<A> {
    type AttentionBlock = A;
    type WithAttentionBlock<T: AttentionBlock> = SpiAttenderBuilder<T>;

    fn with_attention_block<T: AttentionBlock>(
        self,
        attention_block: T,
    ) -> Self::WithAttentionBlock<T> {
        SpiAttenderBuilder { attention_block }
    }

    fn build(self) -> Result<impl AttentionBlock, BuilderError> {
        Ok(self.attention_block)
    }
}
