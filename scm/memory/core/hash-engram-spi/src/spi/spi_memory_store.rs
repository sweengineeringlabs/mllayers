use memory_api::{
    LookupMemoryStoreRequest, LookupMemoryStoreResponse, MemoryError, MemoryStore,
    StoreMemoryStoreRequest, StoreMemoryStoreResponse,
};
use mlautograd::Tensor;
use std::collections::HashMap;
use std::sync::Mutex;

pub(crate) struct SpiMemoryStore {
    pub(crate) table: Mutex<HashMap<u64, Tensor>>,
    pub(crate) dim: usize,
}

impl Default for SpiMemoryStore {
    fn default() -> Self {
        Self {
            table: Mutex::new(HashMap::new()),
            dim: 4,
        }
    }
}

impl MemoryStore for SpiMemoryStore {
    fn id(&self) -> &str {
        "hash_engram_store"
    }

    fn memory_bytes(&self) -> usize {
        let guard = self.table.lock().unwrap_or_else(|e| e.into_inner());
        guard.len() * (self.dim * core::mem::size_of::<f32>() + 16)
    }

    fn store(
        &self,
        request: &StoreMemoryStoreRequest<'_>,
    ) -> Result<StoreMemoryStoreResponse, MemoryError> {
        if request.val().numel() < self.dim {
            return Err(MemoryError::InvalidConfig(format!(
                "expected at least {} elements, got {:?}",
                self.dim,
                request.val().shape()
            )));
        }
        let key = ((request.prev_tok() as u64) << 32) | (request.cur_tok() as u64);
        let mut guard = self.table.lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(key, request.val().clone());
        Ok(StoreMemoryStoreResponse::new(true))
    }

    fn lookup(
        &self,
        request: &LookupMemoryStoreRequest,
    ) -> Result<LookupMemoryStoreResponse, MemoryError> {
        let key = ((request.prev_tok() as u64) << 32) | (request.cur_tok() as u64);
        let guard = self.table.lock().unwrap_or_else(|e| e.into_inner());
        Ok(LookupMemoryStoreResponse::new(guard.get(&key).cloned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hash_engram_store_and_lookup() {
        let mem = SpiMemoryStore::default();
        assert_eq!(mem.memory_bytes(), 0);
        let v = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![1, 4]).expect("v");
        mem.store(&StoreMemoryStoreRequest::new(1, 2, &v)).expect("store");
        assert!(mem.memory_bytes() > 0);
        let got = mem.lookup(&LookupMemoryStoreRequest::new(1, 2)).expect("lookup");
        assert_eq!(got.value().expect("hit").to_vec(), vec![1.0, 2.0, 3.0, 4.0]);
        let miss = mem.lookup(&LookupMemoryStoreRequest::new(9, 9)).expect("miss");
        assert!(miss.value().is_none());
    }
}
