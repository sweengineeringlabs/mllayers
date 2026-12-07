/// Request DTO for [`crate::MemoryStore::lookup`].
///
/// ```compile_fail,E0451
/// use memory_api::LookupMemoryStoreRequest;
/// let _ = LookupMemoryStoreRequest { prev_tok: 0, cur_tok: 1 };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct LookupMemoryStoreRequest {
    prev_tok: u32,
    cur_tok: u32,
}

impl LookupMemoryStoreRequest {
    pub fn new(prev_tok: u32, cur_tok: u32) -> Self { Self { prev_tok, cur_tok } }
    pub fn prev_tok(&self) -> u32 { self.prev_tok }
    pub fn cur_tok(&self) -> u32 { self.cur_tok }
}
