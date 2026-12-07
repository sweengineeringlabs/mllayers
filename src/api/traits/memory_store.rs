use mlautograd::{MlResult, Tensor};

/// Swappable external/host-RAM N-gram or episodic memory layer (`NoMemoryStore`, `HashEngramStore`).
pub trait MemoryStore: Send + Sync {
    fn id(&self) -> &str;
    fn memory_bytes(&self) -> usize;
    fn store(&mut self, prev_tok: u32, cur_tok: u32, val: &Tensor) -> MlResult<()>;
    fn lookup(&self, prev_tok: u32, cur_tok: u32) -> Option<&Tensor>;
}
