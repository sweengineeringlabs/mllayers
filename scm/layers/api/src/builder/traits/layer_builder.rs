use super::super::error::BuilderError;
use crate::attention::AttentionBlock;
use crate::embedding::Embedding;
use crate::memory::MemoryStore;
use crate::state_cache::KvCacheStrategy;
use crate::validation::Validator;
use crate::{Layer, LayerSvc};

/// Type-state builder contract for constructing a composed `LayerSvc`.
///
/// ```compile_fail,E0277
/// use mllayer_api::LayerBuilder;
/// struct NotAnImpl;
/// fn f<B: LayerBuilder>(b: B) { let _ = b.with_attention_block(NotAnImpl); }
/// ```
/// ```compile_fail,E0277
/// use mllayer_api::LayerBuilder;
/// struct NotAnImpl;
/// fn f<B: LayerBuilder>(b: B) { let _ = b.with_embedding(NotAnImpl); }
/// ```
/// ```compile_fail,E0277
/// use mllayer_api::LayerBuilder;
/// struct NotAnImpl;
/// fn f<B: LayerBuilder>(b: B) { let _ = b.with_kv_cache_strategy(NotAnImpl); }
/// ```
/// ```compile_fail,E0277
/// use mllayer_api::LayerBuilder;
/// struct NotAnImpl;
/// fn f<B: LayerBuilder>(b: B) { let _ = b.with_layer(NotAnImpl); }
/// ```
/// ```compile_fail,E0277
/// use mllayer_api::LayerBuilder;
/// struct NotAnImpl;
/// fn f<B: LayerBuilder>(b: B) { let _ = b.with_memory_store(NotAnImpl); }
/// ```
/// ```compile_fail,E0277
/// use mllayer_api::LayerBuilder;
/// struct NotAnImpl;
/// fn f<B: LayerBuilder>(b: B) { let _ = b.with_validator(NotAnImpl); }
/// ```
pub trait LayerBuilder: Sized {
    type Layer: Layer;
    type WithAttentionBlock<T: AttentionBlock>: LayerBuilder<Layer = Self::Layer>;
    type WithEmbedding<T: Embedding>: LayerBuilder<Layer = Self::Layer>;
    type WithKvCacheStrategy<T: KvCacheStrategy>: LayerBuilder<Layer = Self::Layer>;
    type WithLayer<T: Layer>: LayerBuilder<Layer = T>;
    type WithMemoryStore<T: MemoryStore>: LayerBuilder<Layer = Self::Layer>;
    type WithValidator<T: Validator>: LayerBuilder<Layer = Self::Layer>;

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
