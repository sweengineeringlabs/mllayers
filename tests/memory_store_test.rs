use mlautograd::Tensor;
use mllayers::{HashEngramStore, MemoryStore, NoMemoryStore};

#[test]
fn test_memory_store_hash_engram_and_noop() {
    let mut engram = HashEngramStore::new(16);
    let no_mem = NoMemoryStore::new();
    assert_eq!(no_mem.id(), "no_memory");
    assert_eq!(no_mem.memory_bytes(), 0);
    assert!(no_mem.lookup(1, 2).is_none());

    assert_eq!(engram.id(), "hash_engram_store");
    let val = Tensor::randn([1, 16]);
    engram.store(1, 2, &val).unwrap();
    assert!(engram.lookup(1, 2).is_some());
    assert!(engram.memory_bytes() > 0);
}
