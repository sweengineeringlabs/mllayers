use mlautograd::Tensor;
use mllayers::{BatchNorm1d, BatchNorm1dBackward, Layer};

struct DummyBnBackward;
impl BatchNorm1dBackward for DummyBnBackward {
    fn compute_channel_grad(
        &self,
        _channel: usize,
        _grad_output: &Tensor,
        _x_hat: &Tensor,
        _gamma: &Tensor,
    ) -> (f32, f32) {
        (0.0, 2.0)
    }
}

#[test]
fn test_batch_norm1d_backward_trait() {
    let mut bn = BatchNorm1d::new(3);
    let out = bn.forward(&Tensor::randn([4, 3])).unwrap();
    assert_eq!(out.shape(), &[4, 3]);
    let dummy = DummyBnBackward;
    let (dg, db) = dummy.compute_channel_grad(0, &out, &out, &Tensor::ones([3]));
    assert!((dg - 0.0).abs() < 1e-6);
    assert!((db - 2.0).abs() < 1e-6);
}
