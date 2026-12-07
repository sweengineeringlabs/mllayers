use crate::{BuilderError, MemoryStore, MemorizerSvc};

/// Type-state builder contract for constructing a [`MemorizerSvc`].
///
/// ```compile_fail,E0277
/// use memory_api::MemorizerBuilder;
/// struct NotAnImpl;
/// fn f<B: MemorizerBuilder>(b: B) { let _ = b.with_memory_store(NotAnImpl); }
/// ```
pub trait MemorizerBuilder: Sized {
    type MemoryStore: MemoryStore;
    type WithMemoryStore<T: MemoryStore>: MemorizerBuilder<MemoryStore = T>;

    fn with_memory_store<T: MemoryStore>(self, memory_store: T) -> Self::WithMemoryStore<T>;
    fn build(self) -> Result<impl MemorizerSvc, BuilderError>;
}
