use mlautograd::Tensor;
use mllayers_api::attention::AttentionBlock;
use mllayers_api::Layer;
use mllayers_std::{FullGqaAttention, GatedDeltaNet, RecurrentFixedState, StandardKvCache};

#[test]
fn test_step_full_gqa_and_deltanet_e2e() {
    let input = Tensor::randn([1, 16]);
    let mut gqa = FullGqaAttention::new(2, 8);
    let mut kv = StandardKvCache::new(16);
    assert_eq!(gqa.id(), "full_gqa");
    assert_eq!(gqa.step(&input, &mut kv).unwrap().shape(), &[1, 16]);
    assert_eq!(gqa.parameters().len(), 8);

    let mut dn = GatedDeltaNet::new(2, 8);
    let mut state = RecurrentFixedState::new(16, 0.995);
    assert_eq!(dn.id(), "gated_deltanet");
    assert_eq!(dn.step(&input, &mut state).unwrap().shape(), &[1, 16]);
    assert_eq!(dn.parameters().len(), 10);
}
