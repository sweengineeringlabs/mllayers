use std::collections::HashMap;

/// Host-RAM O(1) hashed bigram / Engram lookup store (zero matmul FLOPs).
pub struct HashEngramStore {
    pub(crate) table: HashMap<u64, Tensor>,
    pub(crate) dim: usize,
}

impl HashEngramStore {
    pub fn new(dim: usize) -> Self {
        Self {
            table: HashMap::new(),
            dim,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn len(&self) -> usize {
        self.table.len()
    }

    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }
}

use mlautograd::{MlError, MlResult, Tensor};
use mllayers_api::memory::MemoryStore;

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