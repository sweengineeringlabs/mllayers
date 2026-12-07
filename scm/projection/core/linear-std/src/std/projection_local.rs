use mlautograd::gradient::add::unbroadcast;
use mlautograd::{BackwardOp, Tensor};

pub(crate) struct LinearBackward {
    pub(crate) input_shape: Vec<usize>,
    pub(crate) weight_shape: Vec<usize>,
    pub(crate) bias_shape: Vec<usize>,
}

impl BackwardOp for LinearBackward {
    fn name(&self) -> &str {
        "LinearBackward"
    }

    fn backward(&self, grad_output: &Tensor, saved: &[Tensor]) -> Vec<Tensor> {
        let (input, weight) = (&saved[0], &saved[1]);
        let grad_input = unbroadcast(
            &grad_output
                .matmul_raw(weight)
                .unwrap_or_else(|_| Tensor::zeros(self.input_shape.as_slice())),
            &self.input_shape,
        );
        let grad_weight = match grad_output.transpose_raw(-1, -2) {
            Ok(gt) => unbroadcast(
                &gt.matmul_raw(input)
                    .unwrap_or_else(|_| Tensor::zeros(self.weight_shape.as_slice())),
                &self.weight_shape,
            ),
            Err(_) => Tensor::zeros(self.weight_shape.as_slice()),
        };
        let grad_bias = unbroadcast(grad_output, &self.bias_shape);
        vec![grad_input, grad_weight, grad_bias]
    }
}
