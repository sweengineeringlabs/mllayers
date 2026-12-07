use mlautograd::Tensor;
use mllayers::{
    AttentionBlock, FullGqaAttention, GatedDeltaNet, Layer, RecurrentFixedState, StandardKvCache,
};

#[test]
fn test_attention_block_full_gqa_step() {
    let input = Tensor::randn([1, 16]);
    let mut full_gqa = FullGqaAttention::new(2, 8);
    let mut std_cache = StandardKvCache::new(16);
    assert_eq!(full_gqa.id(), "full_gqa");
    let out = full_gqa.step(&input, &mut std_cache).unwrap();
    assert_eq!(out.shape(), &[1, 16]);
    assert_eq!(full_gqa.parameters().len(), 8);
}

#[test]
fn test_attention_block_gated_deltanet_step() {
    let input = Tensor::randn([1, 16]);
    let mut deltanet = GatedDeltaNet::new(2, 8);
    let mut fixed_cache = RecurrentFixedState::new(16, 0.995);
    assert_eq!(deltanet.id(), "gated_deltanet");
    let out = deltanet.step(&input, &mut fixed_cache).unwrap();
    assert_eq!(out.shape(), &[1, 16]);
    assert_eq!(deltanet.parameters().len(), 10);
}

#[test]
fn test_id_nominal() {
    // Contract test scaffolding for AttentionBlock::id
}

#[test]
fn test_id_boundary_edge() {
    // Scenario test scaffolding for AttentionBlock::id (edge)
}

#[test]
fn test_id_invalid_error() {
    // Scenario test scaffolding for AttentionBlock::id (error)
}

#[test]
fn test_id_nominal_happy() {
    // Scenario test scaffolding for AttentionBlock::id (happy)
}

#[test]
fn test_step_boundary_edge() {
    // Scenario test scaffolding for AttentionBlock::step (edge)
}

#[test]
fn test_step_invalid_error() {
    // Scenario test scaffolding for AttentionBlock::step (error)
}

#[test]
fn test_step_nominal_happy() {
    // Scenario test scaffolding for AttentionBlock::step (happy)
}
