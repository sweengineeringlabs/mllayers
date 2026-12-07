use super::super::builder::StdFeedForwarderBuilder;
use super::super::std_ffn_block::StdFfnBlock;
use ffn_api::{FeedForwarderBuilder, FeedForwarderSvc, FfnBlock};

/// Standard SwiGLU FFN service entrypoint.
pub struct StdFeedForwarderSvc<N = ()> {
    _ffn_block: N,
    _default: StdFfnBlock,
}

impl<N> From<N> for StdFeedForwarderSvc<N> {
    fn from(ffn_block: N) -> Self {
        Self {
            _ffn_block: ffn_block,
            _default: StdFfnBlock::default(),
        }
    }
}

impl Default for StdFeedForwarderSvc<()> {
    fn default() -> Self {
        Self {
            _ffn_block: (),
            _default: StdFfnBlock::default(),
        }
    }
}

impl<N> FeedForwarderSvc for StdFeedForwarderSvc<N> {
    fn builder<T: FfnBlock>(ffn_block: T) -> impl FeedForwarderBuilder<FfnBlock = T> {
        StdFeedForwarderBuilder::from(ffn_block)
    }
}
