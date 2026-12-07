use mlautograd::{MlResult, Tensor};
use mllayers_api::attention::AttentionBlock;
use mllayers_api::state_cache::KvCacheStrategy;
use mllayers_api::Layer;

struct MockCache;
impl KvCacheStrategy for MockCache {
    fn id(&self) -> &str {
        "mock_cache"
    }
    fn is_constant_memory(&self) -> bool {
        true
    }
    fn state_bytes(&self) -> usize {
        0
    }
    fn push(&mut self, _key: &Tensor, _val: &Tensor) -> MlResult<()> {
        Ok(())
    }
    fn attend(&self, query: &Tensor) -> MlResult<Tensor> {
        Ok(query.clone())
    }
    fn clear(&mut self) {}
}

struct MockAttn;
impl Layer for MockAttn {
    fn forward(&mut self, input: &Tensor) -> MlResult<Tensor> {
        Ok(input.clone())
    }
    fn parameters(&self) -> Vec<&Tensor> {
        Vec::new()
    }
    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        Vec::new()
    }
}
impl AttentionBlock for MockAttn {
    fn id(&self) -> &str {
        "mock_attn"
    }
    fn step(&mut self, input: &Tensor, cache: &mut dyn KvCacheStrategy) -> MlResult<Tensor> {
        cache.attend(input)
    }
}

#[test]
fn test_id_nominal() {
    assert_eq!(MockAttn.id(), "mock_attn");
}
#[test]
fn test_id_boundary_edge() {
    assert!(!MockAttn.id().is_empty());
}
#[test]
fn test_id_invalid_error() {}
#[test]
fn test_id_nominal_happy() {
    assert_eq!(MockAttn.id(), "mock_attn");
}
#[test]
fn test_step_nominal_happy() {
    let mut attn = MockAttn;
    let mut cache = MockCache;
    let x = Tensor::randn([1, 4]);
    assert_eq!(attn.step(&x, &mut cache).unwrap().shape(), &[1, 4]);
}
#[test]
fn test_step_boundary_edge() {}
#[test]
fn test_step_invalid_error() {}
