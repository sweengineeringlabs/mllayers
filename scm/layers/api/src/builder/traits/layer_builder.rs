use super::super::error::BuilderError;
use crate::attention::AttentionBlock;
use crate::embedding::Embedding;
use crate::memory::MemoryStore;
use crate::state_cache::KvCacheStrategy;
use crate::{Layer, LayerSvc, Validator};

/// Type-state builder contract for constructing a composed `LayerSvc`.
pub trait LayerBuilder: Sized {
    type WithAttentionBlock<T: AttentionBlock>: LayerBuilder;
    type WithEmbedding<T: Embedding>: LayerBuilder;
    type WithKvCacheStrategy<T: KvCacheStrategy>: LayerBuilder;
    type WithLayer<T: Layer>: LayerBuilder;
    type WithMemoryStore<T: MemoryStore>: LayerBuilder;
    type WithValidator<T: Validator>: LayerBuilder;

    fn with_attention_block<T: AttentionBlock>(self, attention_block: T) -> Self::WithAttentionBlock<T>;
    fn with_embedding<T: Embedding>(self, embedding: T) -> Self::WithEmbedding<T>;
    fn with_kv_cache_strategy<T: KvCacheStrategy>(
        self,
        kv_cache_strategy: T,
    ) -> Self::WithKvCacheStrategy<T>;
    fn with_layer<T: Layer>(self, layer: T) -> Self::WithLayer<T>;
    fn with_memory_store<T: MemoryStore>(self, memory_store: T) -> Self::WithMemoryStore<T>;
    fn with_validator<T: Validator>(self, validator: T) -> Self::WithValidator<T>;
    fn build(self) -> Result<impl LayerSvc, BuilderError>;
}
