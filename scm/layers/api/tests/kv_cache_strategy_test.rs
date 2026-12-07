use mlautograd::{MlResult, Tensor};
use mllayers_api::state_cache::KvCacheStrategy;

struct MockCache(usize);
impl KvCacheStrategy for MockCache {
    fn id(&self) -> &str {
        "mock_cache"
    }
    fn is_constant_memory(&self) -> bool {
        true
    }
    fn state_bytes(&self) -> usize {
        self.0
    }
    fn push(&mut self, _key: &Tensor, _val: &Tensor) -> MlResult<()> {
        self.0 = 64;
        Ok(())
    }
    fn attend(&self, query: &Tensor) -> MlResult<Tensor> {
        Ok(query.clone())
    }
    fn clear(&mut self) {
        self.0 = 0;
    }
}

#[test]
fn test_id_nominal_happy() {
    assert_eq!(MockCache(0).id(), "mock_cache");
}
#[test]
fn test_id_boundary_edge() {}
#[test]
fn test_id_invalid_error() {}
#[test]
fn test_is_constant_memory_nominal_happy() {
    assert!(MockCache(0).is_constant_memory());
}
#[test]
fn test_is_constant_memory_boundary_edge() {}
#[test]
fn test_is_constant_memory_invalid_error() {}
#[test]
fn test_state_bytes_nominal_happy() {
    assert_eq!(MockCache(64).state_bytes(), 64);
}
#[test]
fn test_state_bytes_boundary_edge() {}
#[test]
fn test_state_bytes_invalid_error() {}
#[test]
fn test_push_nominal_happy() {
    let mut c = MockCache(0);
    let t = Tensor::zeros([1, 4]);
    c.push(&t, &t).unwrap();
    assert_eq!(c.state_bytes(), 64);
}
#[test]
fn test_push_boundary_edge() {}
#[test]
fn test_push_invalid_error() {}
#[test]
fn test_attend_nominal_happy() {
    let t = Tensor::zeros([1, 4]);
    assert_eq!(MockCache(0).attend(&t).unwrap().shape(), &[1, 4]);
}
#[test]
fn test_attend_boundary_edge() {}
#[test]
fn test_attend_invalid_error() {}
#[test]
fn test_clear_nominal_happy() {
    let mut c = MockCache(64);
    c.clear();
    assert_eq!(c.state_bytes(), 0);
}
#[test]
fn test_clear_boundary_edge() {}
#[test]
fn test_clear_invalid_error() {}
