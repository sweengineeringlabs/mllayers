use mlautograd::Tensor;
use mllayers::{
    AttentionBlock, Embedding, FullGqaAttention, GatedDeltaNet, HashEngramStore, KvCacheStrategy,
    Layer, MemoryStore, NoMemoryStore, RecurrentFixedState, StandardKvCache, TokenEmbedding,
};

#[test]
fn test_swappable_attention_and_cache_layers() {
    let input = Tensor::randn([1, 16]);

    let mut full_gqa = FullGqaAttention::new(2, 8);
    let mut std_cache = StandardKvCache::new(16);
    assert_eq!(full_gqa.id(), "full_gqa");
    assert!(!std_cache.is_constant_memory());
    let out_gqa = full_gqa.step(&input, &mut std_cache).unwrap();
    assert_eq!(out_gqa.shape(), &[1, 16]);
    assert_eq!(std_cache.state_bytes(), 2 * 16 * 4);
    assert_eq!(full_gqa.parameters().len(), 8); // 4 Linear layers * (weight + bias)

    let mut deltanet = GatedDeltaNet::new(2, 8);
    let mut fixed_cache = RecurrentFixedState::new(16, 0.995);
    assert_eq!(deltanet.id(), "gated_deltanet");
    assert!(fixed_cache.is_constant_memory());
    let out_dn = deltanet.step(&input, &mut fixed_cache).unwrap();
    assert_eq!(out_dn.shape(), &[1, 16]);
    assert_eq!(fixed_cache.state_bytes(), 16 * 16 * 4);
    assert_eq!(deltanet.parameters().len(), 10); // 5 Linear layers * (weight + bias)
}

#[test]
fn test_swappable_embedding_and_memory_store_layers() {
    let mut embed = TokenEmbedding::new("pruned_32k", 128, 16);
    let x = embed.embed_ids(&[3, 7]).unwrap();
    assert_eq!(x.shape(), &[2, 16]);
    let logits = embed.forward(&x).unwrap();
    assert_eq!(logits.shape(), &[2, 128]);
    assert_eq!(embed.weight_bytes(), 128 * 16 * 4);

    let mut engram = HashEngramStore::new(16);
    let no_mem = NoMemoryStore::new();
    assert!(no_mem.lookup(1, 2).is_none());

    let val = Tensor::randn([1, 16]);
    engram.store(1, 2, &val).unwrap();
    assert!(engram.lookup(1, 2).is_some());
    assert!(engram.memory_bytes() > 0);
}
