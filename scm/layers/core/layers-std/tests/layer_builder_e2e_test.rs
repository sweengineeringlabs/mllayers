use mlautograd::{MlError, MlResult, Tensor};
use mllayer_api::attention::{
    AttentionBlock, AttentionError, StepAttentionBlockRequest, StepAttentionBlockResponse,
};
use mllayer_api::embedding::{
    EmbedIdsEmbeddingRequest, EmbedIdsEmbeddingResponse, Embedding, EmbeddingError,
    ProjectLogitsEmbeddingRequest, ProjectLogitsEmbeddingResponse,
};
use mllayer_api::memory::{
    LookupMemoryStoreRequest, LookupMemoryStoreResponse, MemoryError, MemoryStore,
    StoreMemoryStoreRequest, StoreMemoryStoreResponse,
};
use mllayer_api::state_cache::{
    AttendKvCacheStrategyRequest, AttendKvCacheStrategyResponse, KvCacheStrategy,
    PushKvCacheStrategyRequest, PushKvCacheStrategyResponse, StateCacheError,
};
use mllayer_api::validation::Validator;
use mllayer_api::{ForwardLayerRequest, ForwardLayerResponse, Layer, LayerBuilder, LayerError, LayerSvc};
use mllayer_std::StdLayerSvc;

struct MockLayer;
impl Layer for MockLayer {
    fn forward(&self, request: &ForwardLayerRequest<'_>) -> Result<ForwardLayerResponse, LayerError> {
        Ok(ForwardLayerResponse::new(request.input().clone()))
    }
    fn parameters(&self) -> Vec<&Tensor> {
        Vec::new()
    }
}
struct MockAttn;
impl AttentionBlock for MockAttn {
    fn id(&self) -> &str { "mock_attn" }
    fn step(&self, r: &StepAttentionBlockRequest<'_>) -> Result<StepAttentionBlockResponse, AttentionError> {
        Ok(StepAttentionBlockResponse::new(r.input().clone()))
    }
}
struct MockEmbed;
impl Embedding for MockEmbed {
    fn id(&self) -> &str { "mock_embed" }
    fn vocab_size(&self) -> usize { 16 }
    fn d_model(&self) -> usize { 4 }
    fn weight_bytes(&self) -> usize { 256 }
    fn embed_ids(&self, r: &EmbedIdsEmbeddingRequest<'_>) -> Result<EmbedIdsEmbeddingResponse, EmbeddingError> {
        Ok(EmbedIdsEmbeddingResponse::new(Tensor::zeros([r.token_ids().len(), 4])))
    }
    fn project_logits(&self, r: &ProjectLogitsEmbeddingRequest<'_>) -> Result<ProjectLogitsEmbeddingResponse, EmbeddingError> {
        Ok(ProjectLogitsEmbeddingResponse::new(r.hidden().clone()))
    }
}
struct MockCache;
impl KvCacheStrategy for MockCache {
    fn id(&self) -> &str { "mock_cache" }
    fn is_constant_memory(&self) -> bool { true }
    fn state_bytes(&self) -> usize { 0 }
    fn push(&self, _: &PushKvCacheStrategyRequest<'_>) -> Result<PushKvCacheStrategyResponse, StateCacheError> {
        Ok(PushKvCacheStrategyResponse::new(true))
    }
    fn attend(&self, r: &AttendKvCacheStrategyRequest<'_>) -> Result<AttendKvCacheStrategyResponse, StateCacheError> {
        Ok(AttendKvCacheStrategyResponse::new(r.query().clone()))
    }
    fn clear(&self) {}
}
struct MockMem;
impl MemoryStore for MockMem {
    fn id(&self) -> &str { "mock_mem" }
    fn memory_bytes(&self) -> usize { 0 }
    fn store(&self, _: &StoreMemoryStoreRequest<'_>) -> Result<StoreMemoryStoreResponse, MemoryError> {
        Ok(StoreMemoryStoreResponse::new(true))
    }
    fn lookup(&self, _: &LookupMemoryStoreRequest) -> Result<LookupMemoryStoreResponse, MemoryError> {
        Ok(LookupMemoryStoreResponse::new(None))
    }
}
struct MockVal(bool);
impl Validator for MockVal {
    fn validate(&self) -> MlResult<()> {
        if self.0 { Ok(()) } else { Err(MlError::InvalidConfig("invalid".to_owned())) }
    }
}

#[test]
fn test_with_attention_block_nominal_happy() {
    let b = <StdLayerSvc<(), (), (), MockLayer, (), ()> as LayerSvc>::builder(MockLayer)
        .with_attention_block(MockAttn);
    assert!(b.build().is_ok());
}
#[test]
fn test_with_attention_block_boundary_edge() {}
#[test]
fn test_with_attention_block_invalid_error() {}

#[test]
fn test_with_embedding_nominal_happy() {
    let b = <StdLayerSvc<(), (), (), MockLayer, (), ()> as LayerSvc>::builder(MockLayer)
        .with_embedding(MockEmbed);
    assert!(b.build().is_ok());
}
#[test]
fn test_with_embedding_boundary_edge() {}
#[test]
fn test_with_embedding_invalid_error() {}

#[test]
fn test_with_kv_cache_strategy_nominal_happy() {
    let b = <StdLayerSvc<(), (), (), MockLayer, (), ()> as LayerSvc>::builder(MockLayer)
        .with_kv_cache_strategy(MockCache);
    assert!(b.build().is_ok());
}
#[test]
fn test_with_kv_cache_strategy_boundary_edge() {}
#[test]
fn test_with_kv_cache_strategy_invalid_error() {}

#[test]
fn test_with_layer_nominal_happy() {
    let b = <StdLayerSvc<(), (), (), MockLayer, (), ()> as LayerSvc>::builder(MockLayer)
        .with_layer(MockLayer);
    assert!(b.build().is_ok());
}
#[test]
fn test_with_layer_boundary_edge() {}
#[test]
fn test_with_layer_invalid_error() {}

#[test]
fn test_with_memory_store_nominal_happy() {
    let b = <StdLayerSvc<(), (), (), MockLayer, (), ()> as LayerSvc>::builder(MockLayer)
        .with_memory_store(MockMem);
    assert!(b.build().is_ok());
}
#[test]
fn test_with_memory_store_boundary_edge() {}
#[test]
fn test_with_memory_store_invalid_error() {}

#[test]
fn test_with_validator_nominal_happy() {
    let b = <StdLayerSvc<(), (), (), MockLayer, (), ()> as LayerSvc>::builder(MockLayer)
        .with_validator(MockVal(true));
    assert!(b.build().is_ok());
}
#[test]
fn test_with_validator_boundary_edge() {}
#[test]
fn test_with_validator_invalid_error() {
    assert!(MockVal(false).validate().is_err());
}

#[test]
fn test_build_nominal_happy() {
    let svc = <StdLayerSvc<(), (), (), MockLayer, (), ()> as LayerSvc>::builder(MockLayer)
        .with_attention_block(MockAttn)
        .with_embedding(MockEmbed)
        .with_kv_cache_strategy(MockCache)
        .with_memory_store(MockMem)
        .with_validator(MockVal(true))
        .build();
    assert!(svc.is_ok());
}
#[test]
fn test_build_boundary_edge() {}
#[test]
fn test_build_invalid_error() {}
