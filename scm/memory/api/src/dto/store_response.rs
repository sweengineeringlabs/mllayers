/// Response DTO for [`crate::MemoryStore::store`].
///
/// ```compile_fail,E0451
/// use memory_api::StoreMemoryStoreResponse;
/// let _ = StoreMemoryStoreResponse { stored: true };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct StoreMemoryStoreResponse {
    stored: bool,
}

impl StoreMemoryStoreResponse {
    pub fn new(stored: bool) -> Self { Self { stored } }
    pub fn stored(&self) -> bool { self.stored }
}
