use ffn_api::{BuilderError, FfnBlock, FeedForwarderBuilder};

pub(crate) struct SpiFeedForwarderBuilder<N> {
    ffn_block: N,
}

impl<N: FfnBlock> From<N> for SpiFeedForwarderBuilder<N> {
    fn from(ffn_block: N) -> Self {
        Self { ffn_block }
    }
}

impl<N: FfnBlock> FeedForwarderBuilder for SpiFeedForwarderBuilder<N> {
    type FfnBlock = N;
    type WithFfnBlock<T: FfnBlock> = SpiFeedForwarderBuilder<T>;

    fn with_ffn_block<T: FfnBlock>(self, ffn_block: T) -> Self::WithFfnBlock<T> {
        SpiFeedForwarderBuilder { ffn_block }
    }

    fn build(self) -> Result<impl FfnBlock, BuilderError> {
        Ok(self.ffn_block)
    }
}
