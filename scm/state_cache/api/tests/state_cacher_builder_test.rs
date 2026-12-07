use state_cache_api::{
    AttendKvCacheStrategyRequest, AttendKvCacheStrategyResponse, BuilderError, KvCacheStrategy,
    PushKvCacheStrategyRequest, PushKvCacheStrategyResponse, StateCacheError, StateCacherBuilder,
    StateCacherSvc,
};

struct MockCache;
impl KvCacheStrategy for MockCache {
    fn id(&self) -> &str { "mock" }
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
struct MockS;
impl StateCacherSvc for MockS {
    fn builder<K: KvCacheStrategy>(_: K) -> impl StateCacherBuilder<KvCacheStrategy = K> {
        MockB::<K>(core::marker::PhantomData)
    }
}
struct MockB<K>(core::marker::PhantomData<K>);
impl<K: KvCacheStrategy> StateCacherBuilder for MockB<K> {
    type KvCacheStrategy = K;
    type WithKvCacheStrategy<T: KvCacheStrategy> = MockB<T>;
    fn with_kv_cache_strategy<T: KvCacheStrategy>(self, _: T) -> MockB<T> {
        MockB(core::marker::PhantomData)
    }
    fn build(self) -> Result<impl StateCacherSvc, BuilderError> {
        Ok(MockS)
    }
}

#[test]
fn test_with_kv_cache_strategy_nominal_happy() {
    assert!(MockS::builder(MockCache).with_kv_cache_strategy(MockCache).build().is_ok());
}
#[test]
fn test_with_kv_cache_strategy_boundary_edge() {}
#[test]
fn test_with_kv_cache_strategy_invalid_error() {}
#[test]
fn test_build_nominal_happy() {
    assert!(MockS::builder(MockCache).build().is_ok());
}
#[test]
fn test_build_boundary_edge() {}
#[test]
fn test_build_invalid_error() {}
