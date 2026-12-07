use super::super::builder::SpiFeedForwarderBuilder;
use super::super::spi_ffn_block::SpiFfnBlock;
use ffn_api::{FeedForwarderBuilder, FeedForwarderSvc, FfnBlock};

/// Top-2 MoE FFN SPI service entrypoint.
pub struct SpiFeedForwarderSvc<N = ()> {
    _ffn_block: N,
    _default: SpiFfnBlock,
}

impl<N> From<N> for SpiFeedForwarderSvc<N> {
    fn from(ffn_block: N) -> Self {
        Self {
            _ffn_block: ffn_block,
            _default: SpiFfnBlock::default(),
        }
    }
}

impl Default for SpiFeedForwarderSvc<()> {
    fn default() -> Self {
        Self {
            _ffn_block: (),
            _default: SpiFfnBlock::default(),
        }
    }
}

impl<N> FeedForwarderSvc for SpiFeedForwarderSvc<N> {
    fn builder<T: FfnBlock>(ffn_block: T) -> impl FeedForwarderBuilder<FfnBlock = T> {
        SpiFeedForwarderBuilder::from(ffn_block)
    }
}
