use mlautograd::{BackwardOp, Tensor};

pub(crate) struct DropoutBackward;

impl BackwardOp for DropoutBackward {
    fn name(&self) -> &str {
        "DropoutBackward"
    }

    fn backward(&self, grad_output: &Tensor, saved: &[Tensor]) -> Vec<Tensor> {
        vec![grad_output
            .mul_raw(&saved[0])
            .unwrap_or_else(|_| Tensor::zeros(grad_output.shape()))]
    }
}
