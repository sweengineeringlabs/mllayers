use super::super::builder::SpiAttenderBuilder;
use super::super::spi_attention_block::SpiAttentionBlock;
use attention_api::{
    AttenderBuilder, AttenderSvc, AttentionBlock, AttentionError, StepAttentionBlockRequest,
    StepAttentionBlockResponse,
};

/// GatedDeltaNet SPI service entrypoint.
pub struct SpiAttenderSvc<A = ()> {
    _attention_block: A,
    _default: SpiAttentionBlock,
}

impl<A> From<A> for SpiAttenderSvc<A> {
    fn from(attention_block: A) -> Self {
        Self {
            _attention_block: attention_block,
            _default: SpiAttentionBlock::default(),
        }
    }
}

impl Default for SpiAttenderSvc<()> {
    fn default() -> Self {
        Self {
            _attention_block: (),
            _default: SpiAttentionBlock::default(),
        }
    }
}

impl<A> AttenderSvc for SpiAttenderSvc<A> {
    fn builder<T: AttentionBlock>(attention_block: T) -> impl AttenderBuilder<AttentionBlock = T> {
        SpiAttenderBuilder::from(attention_block)
    }
}

impl AttentionBlock for SpiAttenderSvc<()> {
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
