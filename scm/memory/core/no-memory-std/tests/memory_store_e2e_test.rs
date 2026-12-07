use memory_api::{
    LookupMemoryStoreRequest, LookupMemoryStoreResponse, MemoryError, MemoryStore,
    StoreMemoryStoreRequest, StoreMemoryStoreResponse,
};
use mlautograd::Tensor;

struct E2eMemory;
impl MemoryStore for E2eMemory {
    fn id(&self) -> &str { "e2e_memory" }
    fn memory_bytes(&self) -> usize { 0 }
    fn store(&self, r: &StoreMemoryStoreRequest<'_>) -> Result<StoreMemoryStoreResponse, MemoryError> {
        if r.val().numel() == 0 {
            return Err(MemoryError::InvalidConfig("empty".to_owned()));
        }
        Ok(StoreMemoryStoreResponse::new(true))
    }
    fn lookup(&self, r: &LookupMemoryStoreRequest) -> Result<LookupMemoryStoreResponse, MemoryError> {
        if r.cur_tok() == u32::MAX {
            return Err(MemoryError::InvalidConfig("invalid".to_owned()));
        }
        Ok(LookupMemoryStoreResponse::new(None))
    }
}

#[test]
fn test_store_nominal_happy() {
    let t = Tensor::zeros([1, 4]);
    assert!(E2eMemory.store(&StoreMemoryStoreRequest::new(1, 2, &t)).unwrap().stored());
}
#[test]
fn test_store_boundary_edge() {
    let t = Tensor::zeros([1, 1]);
    assert!(E2eMemory.store(&StoreMemoryStoreRequest::new(0, 0, &t)).unwrap().stored());
}
#[test]
fn test_store_invalid_error() {
    let t = Tensor::zeros([0]);
    assert!(E2eMemory.store(&StoreMemoryStoreRequest::new(1, 2, &t)).is_err());
}
#[test]
fn test_lookup_nominal_happy() {
    assert!(E2eMemory.lookup(&LookupMemoryStoreRequest::new(1, 2)).unwrap().value().is_none());
}
#[test]
fn test_lookup_boundary_edge() {
    assert!(E2eMemory.lookup(&LookupMemoryStoreRequest::new(0, 0)).unwrap().value().is_none());
}
#[test]
fn test_lookup_invalid_error() {
    assert!(E2eMemory.lookup(&LookupMemoryStoreRequest::new(0, u32::MAX)).is_err());
}
