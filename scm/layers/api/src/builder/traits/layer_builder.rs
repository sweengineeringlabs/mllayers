use super::super::error::BuilderError;
use crate::attention::AttentionBlock;
use crate::embedding::Embedding;
use crate::memory::MemoryStore;
use crate::state_cache::KvCacheStrategy;
use crate::validation::Validator;
use crate::{Layer, LayerSvc};

/// Type-state builder contract for constructing a composed `LayerSvc`.
pub trait LayerBuilder: Sized {
    type WithAttentionBlock<T: AttentionBlock>: LayerBuilder;
    type WithEmbedding<T: Embedding>: LayerBuilder;
    type WithKvCacheStrategy<T: KvCacheStrategy>: LayerBuilder;
    type WithLayer<T: Layer>: LayerBuilder;
    type WithMemoryStore<T: MemoryStore>: LayerBuilder;
    type WithValidator<T: Validator>: LayerBuilder;

    /// Supply an [`AttentionBlock`] slot.
    ///
    /// ```compile_fail,E0277
    /// use mllayer_api::LayerBuilder;
    /// struct Invalid;
    /// fn check<B: LayerBuilder>(b: B) { let _ = b.with_attention_block(Invalid); }
    /// ```
    fn with_attention_block<T: AttentionBlock>(self, attention_block: T) -> Self::WithAttentionBlock<T>;

    /// Supply an [`Embedding`] slot.
    ///
    /// ```compile_fail,E0277
    /// use mllayer_api::LayerBuilder;
    /// struct Invalid;
    /// fn check<B: LayerBuilder>(b: B) { let _ = b.with_embedding(Invalid); }
    /// ```
    fn with_embedding<T: Embedding>(self, embedding: T) -> Self::WithEmbedding<T>;

    /// Supply a [`KvCacheStrategy`] slot.
    ///
    /// ```compile_fail,E0277
    /// use mllayer_api::LayerBuilder;
    /// struct Invalid;
    /// fn check<B: LayerBuilder>(b: B) { let _ = b.with_kv_cache_strategy(Invalid); }
    /// ```
    fn with_kv_cache_strategy<T: KvCacheStrategy>(
        self,
        kv_cache_strategy: T,
    ) -> Self::WithKvCacheStrategy<T>;

    /// Supply a [`Layer`] slot.
    ///
    /// ```compile_fail,E0277
    /// use mllayer_api::LayerBuilder;
    /// struct Invalid;
    /// fn check<B: LayerBuilder>(b: B) { let _ = b.with_layer(Invalid); }
    /// ```
    fn with_layer<T: Layer>(self, layer: T) -> Self::WithLayer<T>;

    /// Supply a [`MemoryStore`] slot.
    ///
    /// ```compile_fail,E0277
    /// use mllayer_api::LayerBuilder;
    /// struct Invalid;
    /// fn check<B: LayerBuilder>(b: B) { let _ = b.with_memory_store(Invalid); }
    /// ```
    fn with_memory_store<T: MemoryStore>(self, memory_store: T) -> Self::WithMemoryStore<T>;

    /// Supply a [`Validator`] slot.
    ///
    /// ```compile_fail,E0277
    /// use mllayer_api::LayerBuilder;
    /// struct Invalid;
    /// fn check<B: LayerBuilder>(b: B) { let _ = b.with_validator(Invalid); }
    /// ```
    fn with_validator<T: Validator>(self, validator: T) -> Self::WithValidator<T>;

    fn build(self) -> Result<impl LayerSvc, BuilderError>;
}
