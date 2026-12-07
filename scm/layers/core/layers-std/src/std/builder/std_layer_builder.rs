use super::super::svc::StdLayerSvc;
use mllayer_api::attention::AttentionBlock;
use mllayer_api::embedding::Embedding;
use mllayer_api::memory::MemoryStore;
use mllayer_api::state_cache::KvCacheStrategy;
use mllayer_api::validation::Validator;
use mllayer_api::{BuilderError, Layer, LayerBuilder, LayerError, LayerSvc};

/// Type-state builder implementing [`LayerBuilder`] for [`StdLayerSvc`].
pub(crate) struct StdLayerBuilder<A, E, K, L, M, V> {
    attention: Option<A>,
    embedding: Option<E>,
    cache: Option<K>,
    layer: Option<L>,
    memory: Option<M>,
    validator: Option<V>,
}

impl<L: Layer> From<L> for StdLayerBuilder<(), (), (), L, (), ()> {
    fn from(layer: L) -> Self {
        Self {
            attention: None,
            embedding: None,
            cache: None,
            layer: Some(layer),
            memory: None,
            validator: None,
        }
    }
}

impl<A, E, K, L: Layer, M, V> LayerBuilder for StdLayerBuilder<A, E, K, L, M, V> {
    type Layer = L;
    type WithAttentionBlock<T: AttentionBlock> = StdLayerBuilder<T, E, K, L, M, V>;
    type WithEmbedding<T: Embedding> = StdLayerBuilder<A, T, K, L, M, V>;
    type WithKvCacheStrategy<T: KvCacheStrategy> = StdLayerBuilder<A, E, T, L, M, V>;
    type WithLayer<T: Layer> = StdLayerBuilder<A, E, K, T, M, V>;
    type WithMemoryStore<T: MemoryStore> = StdLayerBuilder<A, E, K, L, T, V>;
    type WithValidator<T: Validator> = StdLayerBuilder<A, E, K, L, M, T>;

    fn with_attention_block<T: AttentionBlock>(
        self,
        attention_block: T,
    ) -> Self::WithAttentionBlock<T> {
        StdLayerBuilder {
            attention: Some(attention_block),
            embedding: self.embedding,
            cache: self.cache,
            layer: self.layer,
            memory: self.memory,
            validator: self.validator,
        }
    }

    fn with_embedding<T: Embedding>(self, embedding: T) -> Self::WithEmbedding<T> {
        StdLayerBuilder {
            attention: self.attention,
            embedding: Some(embedding),
            cache: self.cache,
            layer: self.layer,
            memory: self.memory,
            validator: self.validator,
        }
    }

    fn with_kv_cache_strategy<T: KvCacheStrategy>(
        self,
        kv_cache_strategy: T,
    ) -> Self::WithKvCacheStrategy<T> {
        StdLayerBuilder {
            attention: self.attention,
            embedding: self.embedding,
            cache: Some(kv_cache_strategy),
            layer: self.layer,
            memory: self.memory,
            validator: self.validator,
        }
    }

    fn with_layer<T: Layer>(self, layer: T) -> Self::WithLayer<T> {
        StdLayerBuilder {
            attention: self.attention,
            embedding: self.embedding,
            cache: self.cache,
            layer: Some(layer),
            memory: self.memory,
            validator: self.validator,
        }
    }

    fn with_memory_store<T: MemoryStore>(self, memory_store: T) -> Self::WithMemoryStore<T> {
        StdLayerBuilder {
            attention: self.attention,
            embedding: self.embedding,
            cache: self.cache,
            layer: self.layer,
            memory: Some(memory_store),
            validator: self.validator,
        }
    }

    fn with_validator<T: Validator>(self, validator: T) -> Self::WithValidator<T> {
        StdLayerBuilder {
            attention: self.attention,
            embedding: self.embedding,
            cache: self.cache,
            layer: self.layer,
            memory: self.memory,
            validator: Some(validator),
        }
    }

    fn build(self) -> Result<impl LayerSvc, BuilderError> {
        if self.embedding.is_none() && self.attention.is_none() && self.layer.is_none() {
            return Err(LayerError::InvalidConfig(
                "LayerBuilder requires at least one layer or embedding component".to_owned(),
            ));
        }
        Ok(StdLayerSvc::from((
            self.attention,
            self.embedding,
            self.cache,
            self.layer,
            self.memory,
            self.validator,
        )))
    }
}
