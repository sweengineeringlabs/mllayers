use memory_api::{
    LookupMemoryStoreRequest, LookupMemoryStoreResponse, MemoryError, MemoryStore,
    StoreMemoryStoreRequest, StoreMemoryStoreResponse,
};

#[derive(Default)]
pub(crate) struct StdMemoryStore;

impl MemoryStore for StdMemoryStore {
    fn id(&self) -> &str {
        "no_memory"
    }

    fn memory_bytes(&self) -> usize {
        0
    }

    fn store(
        &self,
        _request: &StoreMemoryStoreRequest<'_>,
    ) -> Result<StoreMemoryStoreResponse, MemoryError> {
        Ok(StoreMemoryStoreResponse::new(false))
    }

    fn lookup(
        &self,
        _request: &LookupMemoryStoreRequest,
    ) -> Result<LookupMemoryStoreResponse, MemoryError> {
        Ok(LookupMemoryStoreResponse::new(None))
    }
}
