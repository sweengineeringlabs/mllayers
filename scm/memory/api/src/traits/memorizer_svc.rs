use crate::{MemoryStore, MemorizerBuilder};

/// Domain service factory contract for `MemorizerSvc`.
pub trait MemorizerSvc {
    /// Returns a type-state builder initialized with the given memory store.
    fn builder<M: MemoryStore>(memory_store: M) -> impl MemorizerBuilder<MemoryStore = M>;
}
