use mlautograd::Tensor;
use mllayers_api::Layer;
use mllayers_std::Linear;

#[test]
fn test_layer_e2e() {
    let mut linear = Linear::new(4, 3);
    assert_eq!(linear.parameter_count(), 15);
    assert_eq!(linear.forward(&Tensor::randn([2, 4])).unwrap().shape(), &[2, 3]);
}
