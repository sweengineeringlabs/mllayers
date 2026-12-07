use super::super::svc::SpiMemorizerSvc;
use memory_api::{BuilderError, MemoryStore, MemorizerBuilder, MemorizerSvc};

pub(crate) struct SpiMemorizerBuilder<M> {
    memory_store: M,
}

impl<M: MemoryStore> From<M> for SpiMemorizerBuilder<M> {
    fn from(memory_store: M) -> Self {
        Self { memory_store }
    }
}

impl<M: MemoryStore> MemorizerBuilder for SpiMemorizerBuilder<M> {
    type MemoryStore = M;
    type WithMemoryStore<T: MemoryStore> = SpiMemorizerBuilder<T>;

    fn with_memory_store<T: MemoryStore>(self, memory_store: T) -> Self::WithMemoryStore<T> {
        SpiMemorizerBuilder { memory_store }
    }

    fn build(self) -> Result<impl MemorizerSvc, BuilderError> {
        Ok(SpiMemorizerSvc::from(self.memory_store))
    }
}
