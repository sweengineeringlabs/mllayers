use mlautograd::{MlResult, Tensor};
use crate::api::traits::memory_store::MemoryStore;
use crate::api::types::no_memory_store::NoMemoryStore;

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
