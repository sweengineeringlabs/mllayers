use mlautograd::Tensor;
use mllayers::{KvCacheStrategy, RecurrentFixedState, StandardKvCache};

#[test]
fn test_kv_cache_strategy_standard_grows_linearly() {
    let mut cache = StandardKvCache::new(16);
    assert_eq!(cache.id(), "standard_kv");
    assert!(!cache.is_constant_memory());
    let k = Tensor::randn([1, 16]);
    let v = Tensor::randn([1, 16]);
    cache.push(&k, &v).unwrap();
    assert_eq!(cache.state_bytes(), 2 * 16 * 4);
    let out = cache.attend(&k).unwrap();
    assert_eq!(out.shape(), &[1, 16]);
    cache.clear();
    assert_eq!(cache.state_bytes(), 0);
}

#[test]
fn test_kv_cache_strategy_recurrent_stays_constant() {
    let mut cache = RecurrentFixedState::new(16, 0.995);
    assert_eq!(cache.id(), "recurrent_fixed_state");
    assert!(cache.is_constant_memory());
    let k = Tensor::randn([1, 16]);
    let v = Tensor::randn([1, 16]);
    cache.push(&k, &v).unwrap();
    assert_eq!(cache.state_bytes(), 16 * 16 * 4);
    let out = cache.attend(&k).unwrap();
    assert_eq!(out.shape(), &[1, 16]);
}
