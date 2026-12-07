use super::super::builder::StdMemorizerBuilder;
use super::super::std_memory_store::StdMemoryStore;
use memory_api::{
    LookupMemoryStoreRequest, LookupMemoryStoreResponse, MemoryError, MemoryStore,
    MemorizerBuilder, MemorizerSvc, StoreMemoryStoreRequest, StoreMemoryStoreResponse,
};

/// Baseline no-op memory store service entrypoint.
pub struct StdMemorizerSvc<M = ()> {
    _memory_store: M,
    _default: StdMemoryStore,
}

impl<M> From<M> for StdMemorizerSvc<M> {
    fn from(memory_store: M) -> Self {
        Self {
            _memory_store: memory_store,
            _default: StdMemoryStore,
        }
    }
}

impl Default for StdMemorizerSvc<()> {
    fn default() -> Self {
        Self {
            _memory_store: (),
            _default: StdMemoryStore,
        }
    }
}

impl<M> MemorizerSvc for StdMemorizerSvc<M> {
    fn builder<T: MemoryStore>(memory_store: T) -> impl MemorizerBuilder<MemoryStore = T> {
        StdMemorizerBuilder::from(memory_store)
    }
}

impl MemoryStore for StdMemorizerSvc<()> {
    fn id(&self) -> &str {
        self._default.id()
    }

    fn memory_bytes(&self) -> usize {
        self._default.memory_bytes()
    }

    fn store(
        &self,
        request: &StoreMemoryStoreRequest<'_>,
    ) -> Result<StoreMemoryStoreResponse, MemoryError> {
        self._default.store(request)
    }

    fn lookup(
        &self,
        request: &LookupMemoryStoreRequest,
    ) -> Result<LookupMemoryStoreResponse, MemoryError> {
        self._default.lookup(request)
    }
}
