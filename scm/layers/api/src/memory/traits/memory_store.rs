use super::super::dto::{
    LookupMemoryStoreRequest, LookupMemoryStoreResponse, StoreMemoryStoreRequest,
    StoreMemoryStoreResponse,
};
use super::super::error::MemoryError;

/// Swappable conditional memory / n-gram lookup store contract.
pub trait MemoryStore: Send + Sync {
    /// Returns the unique identifier for this memory store.
    fn id(&self) -> &str;

    /// Returns the current memory footprint in bytes.
    fn memory_bytes(&self) -> usize;

    /// Stores a value tensor keyed by the `(prev_tok, cur_tok)` bigram.
    fn store(
        &self,
        request: &StoreMemoryStoreRequest<'_>,
    ) -> Result<StoreMemoryStoreResponse, MemoryError>;

    /// Looks up the value tensor for a `(prev_tok, cur_tok)` bigram.
    fn lookup(
        &self,
        request: &LookupMemoryStoreRequest,
    ) -> Result<LookupMemoryStoreResponse, MemoryError>;
}
