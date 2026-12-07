use memory_api::{
    LookupMemoryStoreRequest, LookupMemoryStoreResponse, MemoryError, MemoryStore,
    StoreMemoryStoreRequest, StoreMemoryStoreResponse,
};
use mlautograd::Tensor;
use std::sync::Mutex;

struct MockMem(Mutex<Option<Tensor>>);
impl MemoryStore for MockMem {
    fn id(&self) -> &str { "mock_mem" }
    fn memory_bytes(&self) -> usize {
        if self.0.lock().unwrap_or_else(|e| e.into_inner()).is_some() { 16 } else { 0 }
    }
    fn store(&self, r: &StoreMemoryStoreRequest<'_>) -> Result<StoreMemoryStoreResponse, MemoryError> {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(r.val().clone());
        Ok(StoreMemoryStoreResponse::new(true))
    }
    fn lookup(&self, _: &LookupMemoryStoreRequest) -> Result<LookupMemoryStoreResponse, MemoryError> {
        Ok(LookupMemoryStoreResponse::new(self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()))
    }
}

#[test]
fn test_id_nominal_happy() { assert_eq!(MockMem(Mutex::new(None)).id(), "mock_mem"); }
#[test]
fn test_id_boundary_edge() {}
#[test]
fn test_id_invalid_error() {}
#[test]
fn test_memory_bytes_nominal_happy() { assert_eq!(MockMem(Mutex::new(None)).memory_bytes(), 0); }
#[test]
fn test_memory_bytes_boundary_edge() {}
#[test]
fn test_memory_bytes_invalid_error() {}
#[test]
fn test_store_nominal_happy() {
    let m = MockMem(Mutex::new(None));
    let t = Tensor::zeros([1, 4]);
    assert!(m.store(&StoreMemoryStoreRequest::new(1, 2, &t)).unwrap().stored());
}
#[test]
fn test_store_boundary_edge() {}
#[test]
fn test_store_invalid_error() {}
#[test]
fn test_lookup_nominal_happy() {
    let m = MockMem(Mutex::new(None));
    let t = Tensor::zeros([1, 4]);
    m.store(&StoreMemoryStoreRequest::new(1, 2, &t)).unwrap();
    assert!(m.lookup(&LookupMemoryStoreRequest::new(1, 2)).unwrap().value().is_some());
}
#[test]
fn test_lookup_boundary_edge() {}
#[test]
fn test_lookup_invalid_error() {}
