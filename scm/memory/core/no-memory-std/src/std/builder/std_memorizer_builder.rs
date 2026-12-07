use memory_api::{BuilderError, MemoryStore, MemorizerBuilder};

pub(crate) struct StdMemorizerBuilder<M> {
    memory_store: M,
}

impl<M: MemoryStore> From<M> for StdMemorizerBuilder<M> {
    fn from(memory_store: M) -> Self {
        Self { memory_store }
    }
}

impl<M: MemoryStore> MemorizerBuilder for StdMemorizerBuilder<M> {
    type MemoryStore = M;
    type WithMemoryStore<T: MemoryStore> = StdMemorizerBuilder<T>;

    fn with_memory_store<T: MemoryStore>(self, memory_store: T) -> Self::WithMemoryStore<T> {
        StdMemorizerBuilder { memory_store }
    }

    fn build(self) -> Result<impl MemoryStore, BuilderError> {
        Ok(self.memory_store)
    }
}
