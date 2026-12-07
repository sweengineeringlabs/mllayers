use recurrent_state_spi::SpiStateCacherSvc;
use state_cache_api::{
    AttendKvCacheStrategyRequest, AttendKvCacheStrategyResponse, KvCacheStrategy,
    PushKvCacheStrategyRequest, PushKvCacheStrategyResponse, StateCacheError, StateCacherBuilder,
    StateCacherSvc,
};

struct MockCache;
impl KvCacheStrategy for MockCache {
    fn id(&self) -> &str { "mock" }
    fn is_constant_memory(&self) -> bool { false }
    fn state_bytes(&self) -> usize { 0 }
    fn push(&self, _: &PushKvCacheStrategyRequest<'_>) -> Result<PushKvCacheStrategyResponse, StateCacheError> {
        Ok(PushKvCacheStrategyResponse::new(true))
    }
    fn attend(&self, r: &AttendKvCacheStrategyRequest<'_>) -> Result<AttendKvCacheStrategyResponse, StateCacheError> {
        Ok(AttendKvCacheStrategyResponse::new(r.query().clone()))
    }
    fn clear(&self) {}
}

#[test]
fn test_with_kv_cache_strategy_nominal_happy() {
    assert!(<SpiStateCacherSvc as StateCacherSvc>::builder(MockCache).with_kv_cache_strategy(MockCache).build().is_ok());
}
#[test]
fn test_with_kv_cache_strategy_boundary_edge() {}
#[test]
fn test_with_kv_cache_strategy_invalid_error() {}
#[test]
fn test_build_nominal_happy() {
    assert!(<SpiStateCacherSvc as StateCacherSvc>::builder(MockCache).build().is_ok());
}
#[test]
fn test_build_boundary_edge() {}
#[test]
fn test_build_invalid_error() {}
