use mlautograd::Tensor;
use mllayer_api::memory::MemoryError;
use std::collections::HashMap;
use std::sync::Mutex;

pub(crate) struct HashEngramStore {
    pub(crate) table: Mutex<HashMap<u64, Tensor>>,
    pub(crate) dim: usize,
}

impl HashEngramStore {
    pub(crate) fn memory_bytes(&self) -> usize {
        let guard = self.table.lock().unwrap_or_else(|e| e.into_inner());
        guard.len() * (self.dim * core::mem::size_of::<f32>() + 16)
    }

    pub(crate) fn store(&self, prev_tok: u32, cur_tok: u32, val: &Tensor) -> Result<(), MemoryError> {
        if val.numel() < self.dim {
            return Err(MemoryError::InvalidConfig(format!(
                "expected at least {} elements, got {:?}",
                self.dim,
                val.shape()
            )));
        }
        let key = ((prev_tok as u64) << 32) | (cur_tok as u64);
        let mut guard = self.table.lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(key, val.clone());
        Ok(())
    }

    pub(crate) fn lookup(&self, prev_tok: u32, cur_tok: u32) -> Option<Tensor> {
        let key = ((prev_tok as u64) << 32) | (cur_tok as u64);
        let guard = self.table.lock().unwrap_or_else(|e| e.into_inner());
        guard.get(&key).cloned()
    }
}
