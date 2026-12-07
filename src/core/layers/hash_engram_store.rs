use mlautograd::{MlError, MlResult, Tensor};
use crate::api::traits::memory_store::MemoryStore;
use crate::api::types::hash_engram_store::HashEngramStore;

impl MemoryStore for HashEngramStore {
    fn id(&self) -> &str {
        "hash_engram_store"
    }

    fn memory_bytes(&self) -> usize {
        self.table.len() * (self.dim * core::mem::size_of::<f32>() + 16)
    }

    fn store(&mut self, prev_tok: u32, cur_tok: u32, val: &Tensor) -> MlResult<()> {
        if val.numel() < self.dim {
            return Err(MlError::ShapeMismatch {
                expected: vec![1, self.dim],
                got: val.shape().to_vec(),
            });
        }
        let key = ((prev_tok as u64) << 32) | (cur_tok as u64);
        self.table.insert(key, val.clone());
        Ok(())
    }

    fn lookup(&self, prev_tok: u32, cur_tok: u32) -> Option<&Tensor> {
        let key = ((prev_tok as u64) << 32) | (cur_tok as u64);
        self.table.get(&key)
    }
}
