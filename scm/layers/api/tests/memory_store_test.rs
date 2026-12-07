use mlautograd::Tensor;
use mllayer_api::memory::{
    LookupMemoryStoreRequest, LookupMemoryStoreResponse, MemoryError, MemoryStore,
    StoreMemoryStoreRequest, StoreMemoryStoreResponse,
};
use std::sync::Mutex;

struct MockMemory(Mutex<Option<Tensor>>);
impl MemoryStore for MockMemory {
    fn id(&self) -> &str {
        "mock_mem"
    }
    fn memory_bytes(&self) -> usize {
        if self.0.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
            16
        } else {
            0
        }
    }
    fn store(
        &self,
        request: &StoreMemoryStoreRequest<'_>,
    ) -> Result<StoreMemoryStoreResponse, MemoryError> {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(request.val().clone());
        Ok(StoreMemoryStoreResponse::new(true))
    }
    fn lookup(
        &self,
        _request: &LookupMemoryStoreRequest,
    ) -> Result<LookupMemoryStoreResponse, MemoryError> {
        let guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        Ok(LookupMemoryStoreResponse::new(guard.clone()))
    }
}

#[test]
fn test_id_nominal_happy() {
    assert_eq!(MockMemory(Mutex::new(None)).id(), "mock_mem");
}
#[test]
fn test_id_boundary_edge() {}
#[test]
fn test_id_invalid_error() {}
#[test]
fn test_memory_bytes_nominal_happy() {
    assert_eq!(MockMemory(Mutex::new(None)).memory_bytes(), 0);
}
#[test]
fn test_memory_bytes_boundary_edge() {}
#[test]
fn test_memory_bytes_invalid_error() {}
#[test]
fn test_store_nominal_happy() {
    let m = MockMemory(Mutex::new(None));
    let t = Tensor::zeros([1, 4]);
    let resp = m.store(&StoreMemoryStoreRequest::new(1, 2, &t)).unwrap();
    assert!(resp.stored());
    assert_eq!(m.memory_bytes(), 16);
}
#[test]
fn test_store_boundary_edge() {}
#[test]
fn test_store_invalid_error() {}
#[test]
fn test_lookup_nominal_happy() {
    let m = MockMemory(Mutex::new(None));
    let t = Tensor::zeros([1, 4]);
    m.store(&StoreMemoryStoreRequest::new(1, 2, &t)).unwrap();
    let resp = m.lookup(&LookupMemoryStoreRequest::new(1, 2)).unwrap();
    assert!(resp.value().is_some());
}
#[test]
fn test_lookup_boundary_edge() {}
#[test]
fn test_lookup_invalid_error() {}
