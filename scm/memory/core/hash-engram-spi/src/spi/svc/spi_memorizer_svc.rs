use super::super::builder::SpiMemorizerBuilder;
use super::super::spi_memory_store::SpiMemoryStore;
use memory_api::{
    LookupMemoryStoreRequest, LookupMemoryStoreResponse, MemoryError, MemoryStore,
    MemorizerBuilder, MemorizerSvc, StoreMemoryStoreRequest, StoreMemoryStoreResponse,
};

/// Hash-Engram associative memory SPI service entrypoint.
pub struct SpiMemorizerSvc<M = ()> {
    _memory_store: M,
    _default: SpiMemoryStore,
}

impl<M> From<M> for SpiMemorizerSvc<M> {
    fn from(memory_store: M) -> Self {
        Self {
            _memory_store: memory_store,
            _default: SpiMemoryStore::default(),
        }
    }
}

impl Default for SpiMemorizerSvc<()> {
    fn default() -> Self {
        Self {
            _memory_store: (),
            _default: SpiMemoryStore::default(),
        }
    }
}

impl<M> MemorizerSvc for SpiMemorizerSvc<M> {
    fn builder<T: MemoryStore>(memory_store: T) -> impl MemorizerBuilder<MemoryStore = T> {
        SpiMemorizerBuilder::from(memory_store)
    }
}

impl MemoryStore for SpiMemorizerSvc<()> {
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
