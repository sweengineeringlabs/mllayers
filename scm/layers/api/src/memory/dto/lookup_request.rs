/// Request DTO for [`crate::memory::MemoryStore::lookup`].
///
/// ```compile_fail,E0451
/// use mllayer_api::memory::LookupMemoryStoreRequest;
/// let _ = LookupMemoryStoreRequest { prev_tok: 0, cur_tok: 1 };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct LookupMemoryStoreRequest {
    prev_tok: u32,
    cur_tok: u32,
}

impl LookupMemoryStoreRequest {
    /// Creates a new memory store lookup request.
    pub fn new(prev_tok: u32, cur_tok: u32) -> Self {
        Self { prev_tok, cur_tok }
    }

    /// Returns the previous token ID.
    pub fn prev_tok(&self) -> u32 {
        self.prev_tok
    }

    /// Returns the current token ID.
    pub fn cur_tok(&self) -> u32 {
        self.cur_tok
    }
}
