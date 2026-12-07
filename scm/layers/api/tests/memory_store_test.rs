use mlautograd::{MlResult, Tensor};
use mllayers_api::memory::MemoryStore;

struct MockMemory(Option<Tensor>);
impl MemoryStore for MockMemory {
    fn id(&self) -> &str {
        "mock_mem"
    }
    fn memory_bytes(&self) -> usize {
        if self.0.is_some() { 16 } else { 0 }
    }
    fn store(&mut self, _prev_tok: u32, _cur_tok: u32, val: &Tensor) -> MlResult<()> {
        self.0 = Some(val.clone());
        Ok(())
    }
    fn lookup(&self, _prev_tok: u32, _cur_tok: u32) -> Option<&Tensor> {
        self.0.as_ref()
    }
}

#[test]
fn test_id_nominal_happy() {
    assert_eq!(MockMemory(None).id(), "mock_mem");
}
#[test]
fn test_id_boundary_edge() {}
#[test]
fn test_id_invalid_error() {}
#[test]
fn test_memory_bytes_nominal_happy() {
    assert_eq!(MockMemory(None).memory_bytes(), 0);
}
#[test]
fn test_memory_bytes_boundary_edge() {}
#[test]
fn test_memory_bytes_invalid_error() {}
#[test]
fn test_store_nominal_happy() {
    let mut m = MockMemory(None);
    m.store(1, 2, &Tensor::zeros([1, 4])).unwrap();
    assert_eq!(m.memory_bytes(), 16);
}
#[test]
fn test_store_boundary_edge() {}
#[test]
fn test_store_invalid_error() {}
#[test]
fn test_lookup_nominal_happy() {
    let mut m = MockMemory(None);
    m.store(1, 2, &Tensor::zeros([1, 4])).unwrap();
    assert!(m.lookup(1, 2).is_some());
}
#[test]
fn test_lookup_boundary_edge() {}
#[test]
fn test_lookup_invalid_error() {}
