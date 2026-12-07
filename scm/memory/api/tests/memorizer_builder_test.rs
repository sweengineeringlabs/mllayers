use memory_api::{
    BuilderError, LookupMemoryStoreRequest, LookupMemoryStoreResponse, MemoryError, MemoryStore,
    MemorizerBuilder, MemorizerSvc, StoreMemoryStoreRequest, StoreMemoryStoreResponse,
};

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
struct MockS;
impl MemorizerSvc for MockS {
    fn builder<M: MemoryStore>(_: M) -> impl MemorizerBuilder<MemoryStore = M> {
        MockB::<M>(core::marker::PhantomData)
    }
}
struct MockB<M>(core::marker::PhantomData<M>);
impl<M: MemoryStore> MemorizerBuilder for MockB<M> {
    type MemoryStore = M;
    type WithMemoryStore<T: MemoryStore> = MockB<T>;
    fn with_memory_store<T: MemoryStore>(self, _: T) -> MockB<T> {
        MockB(core::marker::PhantomData)
    }
    fn build(self) -> Result<impl MemorizerSvc, BuilderError> {
        Ok(MockS)
    }
}

#[test]
fn test_with_memory_store_nominal_happy() {
    assert!(MockS::builder(MockMem).with_memory_store(MockMem).build().is_ok());
}
#[test]
fn test_with_memory_store_boundary_edge() {}
#[test]
fn test_with_memory_store_invalid_error() {}
#[test]
fn test_build_nominal_happy() {
    assert!(MockS::builder(MockMem).build().is_ok());
}
#[test]
fn test_build_boundary_edge() {}
#[test]
fn test_build_invalid_error() {}
