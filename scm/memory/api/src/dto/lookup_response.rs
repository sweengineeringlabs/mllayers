use mlautograd::Tensor;

/// Response DTO for [`crate::MemoryStore::lookup`].
///
/// ```compile_fail,E0451
/// use memory_api::LookupMemoryStoreResponse;
/// let _ = LookupMemoryStoreResponse { value: None };
/// ```
#[derive(Debug)]
pub struct LookupMemoryStoreResponse {
    value: Option<Tensor>,
}

impl LookupMemoryStoreResponse {
    pub fn new(value: Option<Tensor>) -> Self { Self { value } }
    pub fn value(&self) -> Option<&Tensor> { self.value.as_ref() }
}
