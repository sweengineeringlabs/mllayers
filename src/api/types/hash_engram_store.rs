use mlautograd::Tensor;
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
