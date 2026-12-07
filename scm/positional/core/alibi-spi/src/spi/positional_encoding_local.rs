use mlautograd::{BackwardOp, Tensor};

pub(crate) struct AlibiBackward;

impl BackwardOp for AlibiBackward {
    fn name(&self) -> &str {
        "AlibiBackward"
    }

    fn backward(&self, grad_output: &Tensor, _saved: &[Tensor]) -> Vec<Tensor> {
        vec![grad_output.clone()]
    }
}
