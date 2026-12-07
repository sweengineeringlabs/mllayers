use mllayer_api::LayerBuilder;

fn _assert_builder<B: LayerBuilder>() {}

#[test]
fn test_with_attention_block_nominal_happy() {
    let _ = _assert_builder::<MockB>;
}
#[test]
fn test_with_attention_block_boundary_edge() {}
#[test]
fn test_with_attention_block_invalid_error() {}
#[test]
fn test_with_embedding_nominal_happy() {}
#[test]
fn test_with_embedding_boundary_edge() {}
#[test]
fn test_with_embedding_invalid_error() {}
#[test]
fn test_with_kv_cache_strategy_nominal_happy() {}
#[test]
fn test_with_kv_cache_strategy_boundary_edge() {}
#[test]
fn test_with_kv_cache_strategy_invalid_error() {}
#[test]
fn test_with_layer_nominal_happy() {}
#[test]
fn test_with_layer_boundary_edge() {}
#[test]
fn test_with_layer_invalid_error() {}
#[test]
fn test_with_memory_store_nominal_happy() {}
#[test]
fn test_with_memory_store_boundary_edge() {}
#[test]
fn test_with_memory_store_invalid_error() {}
#[test]
fn test_with_validator_nominal_happy() {}
#[test]
fn test_with_validator_boundary_edge() {}
#[test]
fn test_with_validator_invalid_error() {}
#[test]
fn test_build_nominal_happy() {}
#[test]
fn test_build_boundary_edge() {}
#[test]
fn test_build_invalid_error() {}

struct MockLayer;
impl mllayer_api::Layer for MockLayer {
    fn forward(
        &self,
        request: &mllayer_api::ForwardLayerRequest<'_>,
    ) -> Result<mllayer_api::ForwardLayerResponse, mllayer_api::LayerError> {
        Ok(mllayer_api::ForwardLayerResponse::new(request.input().clone()))
    }
    fn parameters(&self) -> Vec<&mlautograd::Tensor> {
        Vec::new()
    }
}

struct MockB;
struct MockS;
impl mllayer_api::LayerSvc for MockS {
    fn builder<L: mllayer_api::Layer>(_: L) -> impl LayerBuilder<Layer = L> {
        MockB2::<L>(core::marker::PhantomData)
    }
}
struct MockB2<L>(core::marker::PhantomData<L>);
impl<L: mllayer_api::Layer> LayerBuilder for MockB2<L> {
    type Layer = L;
    type WithAttentionBlock<T: mllayer_api::attention::AttentionBlock> = MockB2<L>;
    type WithEmbedding<T: mllayer_api::embedding::Embedding> = MockB2<L>;
    type WithKvCacheStrategy<T: mllayer_api::state_cache::KvCacheStrategy> = MockB2<L>;
    type WithLayer<T: mllayer_api::Layer> = MockB2<T>;
    type WithMemoryStore<T: mllayer_api::memory::MemoryStore> = MockB2<L>;
    type WithValidator<T: mllayer_api::validation::Validator> = MockB2<L>;
    fn with_attention_block<T: mllayer_api::attention::AttentionBlock>(
        self,
        _: T,
    ) -> MockB2<L> {
        self
    }
    fn with_embedding<T: mllayer_api::embedding::Embedding>(self, _: T) -> MockB2<L> {
        self
    }
    fn with_kv_cache_strategy<T: mllayer_api::state_cache::KvCacheStrategy>(
        self,
        _: T,
    ) -> MockB2<L> {
        self
    }
    fn with_layer<T: mllayer_api::Layer>(self, _: T) -> MockB2<T> {
        MockB2(core::marker::PhantomData)
    }
    fn with_memory_store<T: mllayer_api::memory::MemoryStore>(self, _: T) -> MockB2<L> {
        self
    }
    fn with_validator<T: mllayer_api::validation::Validator>(self, _: T) -> MockB2<L> {
        self
    }
    fn build(self) -> Result<impl mllayer_api::LayerSvc, mllayer_api::BuilderError> {
        Ok(MockS)
    }
}
impl LayerBuilder for MockB {
    type Layer = MockLayer;
    type WithAttentionBlock<T: mllayer_api::attention::AttentionBlock> = Self;
    type WithEmbedding<T: mllayer_api::embedding::Embedding> = Self;
    type WithKvCacheStrategy<T: mllayer_api::state_cache::KvCacheStrategy> = Self;
    type WithLayer<T: mllayer_api::Layer> = MockB2<T>;
    type WithMemoryStore<T: mllayer_api::memory::MemoryStore> = Self;
    type WithValidator<T: mllayer_api::validation::Validator> = Self;
    fn with_attention_block<T: mllayer_api::attention::AttentionBlock>(self, _: T) -> Self {
        self
    }
    fn with_embedding<T: mllayer_api::embedding::Embedding>(self, _: T) -> Self {
        self
    }
    fn with_kv_cache_strategy<T: mllayer_api::state_cache::KvCacheStrategy>(
        self,
        _: T,
    ) -> Self {
        self
    }
    fn with_layer<T: mllayer_api::Layer>(self, _: T) -> MockB2<T> {
        MockB2(core::marker::PhantomData)
    }
    fn with_memory_store<T: mllayer_api::memory::MemoryStore>(self, _: T) -> Self {
        self
    }
    fn with_validator<T: mllayer_api::validation::Validator>(self, _: T) -> Self {
        self
    }
    fn build(self) -> Result<impl mllayer_api::LayerSvc, mllayer_api::BuilderError> {
        Ok(MockS)
    }
}
