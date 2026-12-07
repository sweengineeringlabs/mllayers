use mlautograd::Tensor;

/// Request DTO for [`crate::MemoryStore::store`].
///
/// ```compile_fail,E0451
/// use memory_api::StoreMemoryStoreRequest;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = StoreMemoryStoreRequest { prev_tok: 0, cur_tok: 1, val: &t };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct StoreMemoryStoreRequest<'a> {
    prev_tok: u32,
    cur_tok: u32,
    val: &'a Tensor,
}

impl<'a> StoreMemoryStoreRequest<'a> {
    pub fn new(prev_tok: u32, cur_tok: u32, val: &'a Tensor) -> Self {
        Self { prev_tok, cur_tok, val }
    }
    pub fn prev_tok(&self) -> u32 { self.prev_tok }
    pub fn cur_tok(&self) -> u32 { self.cur_tok }
    pub fn val(&self) -> &'a Tensor { self.val }
}
