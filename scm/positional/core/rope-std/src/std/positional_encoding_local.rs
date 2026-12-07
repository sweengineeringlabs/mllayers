use mlautograd::{BackwardOp, Tensor};

pub(crate) struct RopeBackward;

impl BackwardOp for RopeBackward {
    fn name(&self) -> &str {
        "RopeBackward"
    }

    fn backward(&self, grad_output: &Tensor, _saved: &[Tensor]) -> Vec<Tensor> {
        vec![grad_output.clone()]
    }
}
