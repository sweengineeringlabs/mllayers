use mlautograd::Tensor;
use mllayers_api::state_cache::KvCacheStrategy;
use mllayers_std::{RecurrentFixedState, StandardKvCache};

#[test]
fn test_kv_cache_strategy_e2e() {
    let k = Tensor::randn([1, 16]);
    let v = Tensor::randn([1, 16]);
    let mut kv = StandardKvCache::new(16);
    assert!(!kv.is_constant_memory());
    kv.push(&k, &v).unwrap();
    assert_eq!(kv.state_bytes(), 2 * 16 * 4);
    assert_eq!(kv.attend(&k).unwrap().shape(), &[1, 16]);

    let mut rec = RecurrentFixedState::new(16, 0.995);
    assert!(rec.is_constant_memory());
    rec.push(&k, &v).unwrap();
    assert_eq!(rec.state_bytes(), 16 * 16 * 4);
    assert_eq!(rec.attend(&k).unwrap().shape(), &[1, 16]);
}
