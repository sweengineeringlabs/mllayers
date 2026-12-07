/// Baseline no-op external memory store (all recall must come from `KvCacheStrategy`).
#[derive(Debug, Default, Clone, Copy)]
pub struct NoMemoryStore;

impl NoMemoryStore {
    pub fn new() -> Self {
        Self
    }
}

use mlautograd::{MlResult, Tensor};
use mllayers_api::memory::MemoryStore;

impl MemoryStore for NoMemoryStore {
    fn id(&self) -> &str {
        "no_memory"
    }

    fn memory_bytes(&self) -> usize {
        0
    }

    fn store(&mut self, _prev_tok: u32, _cur_tok: u32, _val: &Tensor) -> MlResult<()> {
        Ok(())
    }

    fn lookup(&self, _prev_tok: u32, _cur_tok: u32) -> Option<&Tensor> {
        None
    }
}