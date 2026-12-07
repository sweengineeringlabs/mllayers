use mlautograd::{MlError, MlResult, Tensor};
use mllayer_api::attention::AttentionBlock;
use mllayer_api::embedding::Embedding;
use mllayer_api::memory::MemoryStore;
use mllayer_api::state_cache::KvCacheStrategy;
use mllayer_api::validation::Validator;
use mllayer_api::{BuilderError, Layer, LayerBuilder, LayerError, LayerSvc};

/// Composed pure-Rust layer pipeline assembled via [`StdLayerBuilder`].
pub struct StdLayerSvc<A, E, K, L, M, V> {
    attention: Option<A>,
    embedding: Option<E>,
    cache: Option<K>,
    layer: Option<L>,
    memory: Option<M>,
    validator: Option<V>,
}

use super::relu::Relu;

impl<A, E, K, L, M, V> LayerSvc for StdLayerSvc<A, E, K, L, M, V> {
    fn builder<T: Layer>(layer: T) -> impl LayerBuilder<Layer = T> {
        StdLayerBuilder::<(), (), (), Relu, (), ()>::new().with_layer(layer)
    }
}

impl<A, E, K, L, M, V> StdLayerSvc<A, E, K, L, M, V>
where
    A: AttentionBlock,
    E: Embedding,
    K: KvCacheStrategy,
    M: MemoryStore,
{
    /// Run a single composed token step through `Embedding -> MemoryStore -> AttentionBlock(KvCacheStrategy)`.
    pub fn step_token(&mut self, prev_tok: u32, cur_tok: u32) -> MlResult<Tensor> {
        let embed = self.embedding.as_ref().ok_or_else(|| {
            MlError::InvalidConfig("StdLayerSvc requires an Embedding component".to_owned())
        })?;
        let x = embed.embed_ids(&[cur_tok as usize])?;
        if let Some(mem) = &self.memory {
            if let Some(hit) = mem.lookup(prev_tok, cur_tok) {
                return Ok(hit.clone());
            }
        }
        match (&mut self.attention, &mut self.cache) {
            (Some(attn), Some(cache)) => attn.step(&x, cache),
            (Some(attn), None) => attn.forward(&x),
            _ => Ok(x),
        }
    }

    pub fn store_memory(&mut self, prev_tok: u32, cur_tok: u32, val: &Tensor) -> MlResult<()> {
        if let Some(mem) = &mut self.memory {
            mem.store(prev_tok, cur_tok, val)?;
        }
        Ok(())
    }

    pub fn cache_state_bytes(&self) -> usize {
        self.cache.as_ref().map_or(0, |c| c.state_bytes())
    }

    pub fn embedding_weight_bytes(&self) -> usize {
        self.embedding.as_ref().map_or(0, |e| e.weight_bytes())
    }

    pub fn memory_bytes(&self) -> usize {
        self.memory.as_ref().map_or(0, |m| m.memory_bytes())
    }
}

impl<A, E, K, L, M, V> StdLayerSvc<A, E, K, L, M, V>
where
    L: Layer,
    V: Validator,
{
    pub fn validate_and_forward(&mut self, input: &Tensor) -> MlResult<Tensor> {
        if let Some(val) = &self.validator {
            val.validate()?;
        }
        let layer = self.layer.as_mut().ok_or_else(|| {
            MlError::InvalidConfig("StdLayerSvc requires a Layer component".to_owned())
        })?;
        layer.forward(input)
    }
}

/// Type-state builder implementing [`LayerBuilder`] for [`StdLayerSvc`].
pub struct StdLayerBuilder<A, E, K, L, M, V> {
    attention: Option<A>,
    embedding: Option<E>,
    cache: Option<K>,
    layer: Option<L>,
    memory: Option<M>,
    validator: Option<V>,
}

impl StdLayerBuilder<(), (), (), Relu, (), ()> {
    pub fn new() -> Self {
        Self {
            attention: None,
            embedding: None,
            cache: None,
            layer: None,
            memory: None,
            validator: None,
        }
    }
}

impl StdLayerBuilder<(), (), (), (), (), ()> {
    /// Construct a typed `StdLayerSvc` directly without type erasure.
    pub fn build_typed<A, E, K, L, M, V>(
        builder: StdLayerBuilder<A, E, K, L, M, V>,
    ) -> Result<StdLayerSvc<A, E, K, L, M, V>, BuilderError> {
        if builder.embedding.is_none() && builder.attention.is_none() && builder.layer.is_none() {
            return Err(LayerError::InvalidConfig(
                "LayerBuilder requires at least one layer or embedding component".to_owned(),
            ));
        }
        Ok(StdLayerSvc {
            attention: builder.attention,
            embedding: builder.embedding,
            cache: builder.cache,
            layer: builder.layer,
            memory: builder.memory,
            validator: builder.validator,
        })
    }
}

impl Default for StdLayerBuilder<(), (), (), Relu, (), ()> {
    fn default() -> Self {
        Self::new()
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
        StdLayerBuilder::build_typed(self)
    }
}
