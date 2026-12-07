use mlautograd::Tensor;

/// Response DTO for [`crate::memory::MemoryStore::lookup`].
///
/// ```compile_fail,E0451
/// use mllayer_api::memory::LookupMemoryStoreResponse;
/// let _ = LookupMemoryStoreResponse { value: None };
/// ```
#[derive(Debug)]
pub struct LookupMemoryStoreResponse {
    value: Option<Tensor>,
}

impl LookupMemoryStoreResponse {
    /// Creates a new memory store lookup response.
    pub fn new(value: Option<Tensor>) -> Self {
        Self { value }
    }

    /// Returns an optional reference to the retrieved tensor.
    pub fn value(&self) -> Option<&Tensor> {
        self.value.as_ref()
    }
}
