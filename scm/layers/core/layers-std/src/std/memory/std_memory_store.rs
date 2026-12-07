use super::memory_store_local::HashEngramStore;
use mllayer_api::memory::{
    LookupMemoryStoreRequest, LookupMemoryStoreResponse, MemoryError, MemoryStore,
    StoreMemoryStoreRequest, StoreMemoryStoreResponse,
};

/// Standard pure-Rust conditional memory store implementations.
pub(crate) enum StdMemoryStore {
    HashEngram(HashEngramStore),
    None,
}

impl MemoryStore for StdMemoryStore {
    fn id(&self) -> &str {
        match self {
            Self::HashEngram(_) => "hash_engram_store",
            Self::None => "no_memory",
        }
    }

    fn memory_bytes(&self) -> usize {
        match self {
            Self::HashEngram(s) => s.memory_bytes(),
            Self::None => 0,
        }
    }

    fn store(
        &self,
        request: &StoreMemoryStoreRequest<'_>,
    ) -> Result<StoreMemoryStoreResponse, MemoryError> {
        match self {
            Self::HashEngram(s) => {
                s.store(request.prev_tok(), request.cur_tok(), request.val())?;
                Ok(StoreMemoryStoreResponse::new(true))
            }
            Self::None => Ok(StoreMemoryStoreResponse::new(false)),
        }
    }

    fn lookup(
        &self,
        request: &LookupMemoryStoreRequest,
    ) -> Result<LookupMemoryStoreResponse, MemoryError> {
        let value = match self {
            Self::HashEngram(s) => s.lookup(request.prev_tok(), request.cur_tok()),
            Self::None => None,
        };
        Ok(LookupMemoryStoreResponse::new(value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlautograd::Tensor;
    use std::collections::HashMap;
    use std::sync::Mutex;

    #[test]
    fn test_hash_engram_and_none_happy() {
        let engram = StdMemoryStore::HashEngram(HashEngramStore {
            table: Mutex::new(HashMap::new()),
            dim: 4,
        });
        let v = Tensor::ones([1, 4]);
        assert!(engram.store(&StoreMemoryStoreRequest::new(1, 2, &v)).expect("store").stored());
        assert!(engram.memory_bytes() > 0);
        let hit = engram.lookup(&LookupMemoryStoreRequest::new(1, 2)).expect("lookup");
        assert!(hit.value().is_some());

        let none = StdMemoryStore::None;
        assert_eq!(none.memory_bytes(), 0);
        assert!(!none.store(&StoreMemoryStoreRequest::new(1, 2, &v)).expect("store").stored());
    }
}
