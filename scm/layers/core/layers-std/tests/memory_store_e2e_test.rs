use mlautograd::Tensor;
use mllayers_api::memory::MemoryStore;
use mllayers_std::{HashEngramStore, NoMemoryStore};

#[test]
fn test_memory_store_e2e() {
    let mut engram = HashEngramStore::new(16);
    let no_mem = NoMemoryStore::new();
    assert_eq!(no_mem.id(), "no_memory");
    assert!(no_mem.lookup(1, 2).is_none());

    let val = Tensor::randn([1, 16]);
    engram.store(1, 2, &val).unwrap();
    assert!(engram.lookup(1, 2).is_some());
    assert!(engram.memory_bytes() > 0);
}
