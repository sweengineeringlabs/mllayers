use mlautograd::Tensor;
use mllayer_api::LayerBuilder;
use mllayer_std::{
    FullGqaAttention, GatedDeltaNet, HashEngramStore, NoMemoryStore, RecurrentFixedState,
    StandardKvCache, StdLayerBuilder, TokenEmbedding,
};

#[test]
fn test_layer_builder_swaps_gqa_and_deltanet_pipelines() {
    // 1. FullGqa + StandardKvCache + Dense embedding + NoMemory
    let b1 = StdLayerBuilder::new()
        .with_attention_block(FullGqaAttention::new(2, 8))
        .with_kv_cache_strategy(StandardKvCache::new(16))
        .with_embedding(TokenEmbedding::new("dense_151k", 256, 16))
        .with_memory_store(NoMemoryStore::new());
    let mut svc1 = StdLayerBuilder::build_typed(b1).unwrap();
    let out1 = svc1.step_token(1, 2).unwrap();
    assert_eq!(out1.shape(), &[1, 16]);
    assert_eq!(svc1.cache_state_bytes(), 2 * 16 * 4);
    assert_eq!(svc1.memory_bytes(), 0);

    // 2. GatedDeltaNet + RecurrentFixedState + Pruned embedding + HashEngramStore
    let b2 = StdLayerBuilder::new()
        .with_attention_block(GatedDeltaNet::new(2, 8))
        .with_kv_cache_strategy(RecurrentFixedState::new(16, 0.995))
        .with_embedding(TokenEmbedding::new("pruned_32k", 64, 16))
        .with_memory_store(HashEngramStore::new(16));
    let mut svc2 = StdLayerBuilder::build_typed(b2).unwrap();
    let expected = Tensor::ones([1, 16]);
    svc2.store_memory(7, 42, &expected).unwrap();
    let hit = svc2.step_token(7, 42).unwrap();
    assert_eq!(hit.shape(), &[1, 16]);
    assert_eq!(hit.to_vec(), expected.to_vec());
    assert!(svc2.embedding_weight_bytes() < svc1.embedding_weight_bytes());
    assert!(svc2.memory_bytes() > 0);
}
