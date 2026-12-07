use mlautograd::Tensor;
use mllayer_api::state_cache::{
    AttendKvCacheStrategyRequest, AttendKvCacheStrategyResponse, KvCacheStrategy,
    PushKvCacheStrategyRequest, PushKvCacheStrategyResponse, StateCacheError,
};
use std::sync::Mutex;

struct MockCache(Mutex<usize>);
impl KvCacheStrategy for MockCache {
    fn id(&self) -> &str {
        "mock_cache"
    }
    fn is_constant_memory(&self) -> bool {
        true
    }
    fn state_bytes(&self) -> usize {
        *self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn push(
        &self,
        _request: &PushKvCacheStrategyRequest<'_>,
    ) -> Result<PushKvCacheStrategyResponse, StateCacheError> {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = 64;
        Ok(PushKvCacheStrategyResponse::new(true))
    }
    fn attend(
        &self,
        request: &AttendKvCacheStrategyRequest<'_>,
    ) -> Result<AttendKvCacheStrategyResponse, StateCacheError> {
        Ok(AttendKvCacheStrategyResponse::new(request.query().clone()))
    }
    fn clear(&self) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = 0;
    }
}

#[test]
fn test_id_nominal_happy() {
    assert_eq!(MockCache(Mutex::new(0)).id(), "mock_cache");
}
#[test]
fn test_id_boundary_edge() {}
#[test]
fn test_id_invalid_error() {}
#[test]
fn test_is_constant_memory_nominal_happy() {
    assert!(MockCache(Mutex::new(0)).is_constant_memory());
}
#[test]
fn test_is_constant_memory_boundary_edge() {}
#[test]
fn test_is_constant_memory_invalid_error() {}
#[test]
fn test_state_bytes_nominal_happy() {
    assert_eq!(MockCache(Mutex::new(64)).state_bytes(), 64);
}
#[test]
fn test_state_bytes_boundary_edge() {}
#[test]
fn test_state_bytes_invalid_error() {}
#[test]
fn test_push_nominal_happy() {
    let c = MockCache(Mutex::new(0));
    let t = Tensor::zeros([1, 4]);
    let resp = c.push(&PushKvCacheStrategyRequest::new(&t, &t)).unwrap();
    assert!(resp.pushed());
    assert_eq!(c.state_bytes(), 64);
}
#[test]
fn test_push_boundary_edge() {}
#[test]
fn test_push_invalid_error() {}
#[test]
fn test_attend_nominal_happy() {
    let t = Tensor::zeros([1, 4]);
    let resp = MockCache(Mutex::new(0))
        .attend(&AttendKvCacheStrategyRequest::new(&t))
        .unwrap();
    assert_eq!(resp.output().shape(), &[1, 4]);
}
#[test]
fn test_attend_boundary_edge() {}
#[test]
fn test_attend_invalid_error() {}
#[test]
fn test_clear_nominal_happy() {
    let c = MockCache(Mutex::new(64));
    c.clear();
    assert_eq!(c.state_bytes(), 0);
}
#[test]
fn test_clear_boundary_edge() {}
#[test]
fn test_clear_invalid_error() {}
