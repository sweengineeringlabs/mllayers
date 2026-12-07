use mlautograd::Tensor;
use state_cache_api::{
    AttendKvCacheStrategyRequest, AttendKvCacheStrategyResponse, KvCacheStrategy,
    PushKvCacheStrategyRequest, PushKvCacheStrategyResponse, StateCacheError,
};

struct E2eCache;
impl KvCacheStrategy for E2eCache {
    fn id(&self) -> &str { "e2e_cache" }
    fn is_constant_memory(&self) -> bool { false }
    fn state_bytes(&self) -> usize { 0 }
    fn push(&self, r: &PushKvCacheStrategyRequest<'_>) -> Result<PushKvCacheStrategyResponse, StateCacheError> {
        if r.key().numel() == 0 {
            return Err(StateCacheError::InvalidConfig("empty".to_owned()));
        }
        Ok(PushKvCacheStrategyResponse::new(true))
    }
    fn attend(&self, r: &AttendKvCacheStrategyRequest<'_>) -> Result<AttendKvCacheStrategyResponse, StateCacheError> {
        if r.query().numel() == 0 {
            return Err(StateCacheError::InvalidConfig("empty".to_owned()));
        }
        Ok(AttendKvCacheStrategyResponse::new(r.query().clone()))
    }
    fn clear(&self) {}
}

#[test]
fn test_push_nominal_happy() {
    let t = Tensor::zeros([1, 4]);
    assert!(E2eCache.push(&PushKvCacheStrategyRequest::new(&t, &t)).unwrap().pushed());
}
#[test]
fn test_push_boundary_edge() {
    let t = Tensor::zeros([1, 1]);
    assert!(E2eCache.push(&PushKvCacheStrategyRequest::new(&t, &t)).unwrap().pushed());
}
#[test]
fn test_push_invalid_error() {
    let t = Tensor::zeros([0]);
    assert!(E2eCache.push(&PushKvCacheStrategyRequest::new(&t, &t)).is_err());
}
#[test]
fn test_attend_nominal_happy() {
    let t = Tensor::zeros([1, 4]);
    assert_eq!(E2eCache.attend(&AttendKvCacheStrategyRequest::new(&t)).unwrap().output().shape(), &[1, 4]);
}
#[test]
fn test_attend_boundary_edge() {
    let t = Tensor::zeros([1, 1]);
    assert_eq!(E2eCache.attend(&AttendKvCacheStrategyRequest::new(&t)).unwrap().output().shape(), &[1, 1]);
}
#[test]
fn test_attend_invalid_error() {
    let t = Tensor::zeros([0]);
    assert!(E2eCache.attend(&AttendKvCacheStrategyRequest::new(&t)).is_err());
}
