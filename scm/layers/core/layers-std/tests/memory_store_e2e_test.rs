use mlautograd::Tensor;
use mllayer_api::memory::{
    LookupMemoryStoreRequest, LookupMemoryStoreResponse, MemoryError, MemoryStore,
    StoreMemoryStoreRequest, StoreMemoryStoreResponse,
};

struct E2eMemory;
impl MemoryStore for E2eMemory {
    fn id(&self) -> &str { "e2e_memory" }
    fn memory_bytes(&self) -> usize { 0 }
    fn store(&self, request: &StoreMemoryStoreRequest<'_>) -> Result<StoreMemoryStoreResponse, MemoryError> {
        if request.val().numel() == 0 {
            return Err(MemoryError::InvalidConfig("empty val".to_owned()));
        }
        Ok(StoreMemoryStoreResponse::new(true))
    }
    fn lookup(&self, request: &LookupMemoryStoreRequest) -> Result<LookupMemoryStoreResponse, MemoryError> {
        if request.cur_tok() == u32::MAX {
            return Err(MemoryError::InvalidConfig("invalid token".to_owned()));
        }
        Ok(LookupMemoryStoreResponse::new(None))
    }
}

#[test]
fn test_store_nominal_happy() {
    let t = Tensor::zeros([1, 4]);
    assert!(E2eMemory.store(&StoreMemoryStoreRequest::new(1, 2, &t)).expect("store").stored());
}
#[test]
fn test_store_boundary_edge() {
    let t = Tensor::zeros([1, 1]);
    assert!(E2eMemory.store(&StoreMemoryStoreRequest::new(0, 0, &t)).expect("store").stored());
}
#[test]
fn test_store_invalid_error() {
    let t = Tensor::zeros([0]);
    assert!(E2eMemory.store(&StoreMemoryStoreRequest::new(1, 2, &t)).is_err());
}

#[test]
fn test_lookup_nominal_happy() {
    assert!(E2eMemory.lookup(&LookupMemoryStoreRequest::new(1, 2)).expect("lookup").value().is_none());
}
#[test]
fn test_lookup_boundary_edge() {
    assert!(E2eMemory.lookup(&LookupMemoryStoreRequest::new(0, 0)).expect("lookup").value().is_none());
}
#[test]
fn test_lookup_invalid_error() {
    assert!(E2eMemory.lookup(&LookupMemoryStoreRequest::new(0, u32::MAX)).is_err());
}
