/// Response DTO for [`crate::memory::MemoryStore::store`].
///
/// ```compile_fail,E0451
/// use mllayer_api::memory::StoreMemoryStoreResponse;
/// let _ = StoreMemoryStoreResponse { stored: true };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct StoreMemoryStoreResponse {
    stored: bool,
}

impl StoreMemoryStoreResponse {
    /// Creates a new memory store write response.
    pub fn new(stored: bool) -> Self {
        Self { stored }
    }

    /// Returns `true` if the value was stored.
    pub fn stored(&self) -> bool {
        self.stored
    }
}
