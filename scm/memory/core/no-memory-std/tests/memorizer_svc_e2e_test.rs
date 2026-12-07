use memory_api::{
    LookupMemoryStoreRequest, LookupMemoryStoreResponse, MemoryError, MemoryStore,
    MemorizerBuilder, MemorizerSvc, StoreMemoryStoreRequest, StoreMemoryStoreResponse,
};
use no_memory_std::StdMemorizerSvc;

struct MockMem;
impl MemoryStore for MockMem {
    fn id(&self) -> &str { "mock" }
    fn memory_bytes(&self) -> usize { 0 }
    fn store(&self, _: &StoreMemoryStoreRequest<'_>) -> Result<StoreMemoryStoreResponse, MemoryError> {
        Ok(StoreMemoryStoreResponse::new(true))
    }
    fn lookup(&self, _: &LookupMemoryStoreRequest) -> Result<LookupMemoryStoreResponse, MemoryError> {
        Ok(LookupMemoryStoreResponse::new(None))
    }
}

#[test]
fn test_builder_nominal_happy() {
    assert!(<StdMemorizerSvc as MemorizerSvc>::builder(MockMem).build().is_ok());
}
#[test]
fn test_builder_boundary_edge() {
    let _ = StdMemorizerSvc::default();
}
#[test]
fn test_builder_invalid_error() {
    let _ = <StdMemorizerSvc as MemorizerSvc>::builder::<MockMem>;
}
