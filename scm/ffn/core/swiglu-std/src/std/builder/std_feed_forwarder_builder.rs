use ffn_api::{BuilderError, FfnBlock, FeedForwarderBuilder};

pub(crate) struct StdFeedForwarderBuilder<N> {
    ffn_block: N,
}

impl<N: FfnBlock> From<N> for StdFeedForwarderBuilder<N> {
    fn from(ffn_block: N) -> Self {
        Self { ffn_block }
    }
}

impl<N: FfnBlock> FeedForwarderBuilder for StdFeedForwarderBuilder<N> {
    type FfnBlock = N;
    type WithFfnBlock<T: FfnBlock> = StdFeedForwarderBuilder<T>;

    fn with_ffn_block<T: FfnBlock>(self, ffn_block: T) -> Self::WithFfnBlock<T> {
        StdFeedForwarderBuilder { ffn_block }
    }

    fn build(self) -> Result<impl FfnBlock, BuilderError> {
        Ok(self.ffn_block)
    }
}
