use mlautograd::Tensor;
use mllayers::{Layer, Linear};

#[test]
fn test_layer_forward_and_parameter_count() {
    let mut linear = Linear::new(4, 3);
    assert_eq!(linear.parameter_count(), 4 * 3 + 3);
    let out = linear.forward(&Tensor::randn([2, 4])).unwrap();
    assert_eq!(out.shape(), &[2, 3]);
}
