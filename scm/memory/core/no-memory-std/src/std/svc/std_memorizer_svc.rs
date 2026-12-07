use super::super::builder::StdMemorizerBuilder;
use super::super::std_memory_store::StdMemoryStore;
use memory_api::{MemoryStore, MemorizerBuilder, MemorizerSvc};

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
