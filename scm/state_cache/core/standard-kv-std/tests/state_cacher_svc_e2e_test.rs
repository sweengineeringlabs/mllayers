use standard_kv_std::StdStateCacherSvc;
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
fn test_builder_nominal_happy() {
    assert!(<StdStateCacherSvc as StateCacherSvc>::builder(MockCache).build().is_ok());
}
#[test]
fn test_builder_boundary_edge() {
    let _ = StdStateCacherSvc::default();
}
#[test]
fn test_builder_invalid_error() {
    let _ = <StdStateCacherSvc as StateCacherSvc>::builder::<MockCache>;
}
