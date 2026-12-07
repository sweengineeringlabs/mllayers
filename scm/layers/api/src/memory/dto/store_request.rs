use mlautograd::Tensor;

/// Request DTO for [`crate::memory::MemoryStore::store`].
///
/// ```compile_fail,E0451
/// use mllayer_api::memory::StoreMemoryStoreRequest;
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
    /// Creates a new memory store write request.
    pub fn new(prev_tok: u32, cur_tok: u32, val: &'a Tensor) -> Self {
        Self { prev_tok, cur_tok, val }
    }

    /// Returns the previous token ID.
    pub fn prev_tok(&self) -> u32 {
        self.prev_tok
    }

    /// Returns the current token ID.
    pub fn cur_tok(&self) -> u32 {
        self.cur_tok
    }

    /// Returns the value tensor to store.
    pub fn val(&self) -> &'a Tensor {
        self.val
    }
}
