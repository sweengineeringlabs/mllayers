use mlautograd::gradient::add::unbroadcast;
use mlautograd::{BackwardOp, Tensor};

pub(crate) struct LoraLinearBackward {
    pub(crate) input_shape: Vec<usize>,
    pub(crate) lora_a_shape: Vec<usize>,
    pub(crate) lora_b_shape: Vec<usize>,
    pub(crate) scale: f32,
}

impl BackwardOp for LoraLinearBackward {
    fn name(&self) -> &str {
        "LoraLinearBackward"
    }

    fn backward(&self, grad_output: &Tensor, saved: &[Tensor]) -> Vec<Tensor> {
        let (lora_input, base_weight, lora_a, lora_b) =
            (&saved[0], &saved[1], &saved[2], &saved[3]);
        let lora_b_t = lora_b
            .transpose_raw(-1, -2)
            .unwrap_or_else(|_| Tensor::zeros(self.lora_b_shape.as_slice()));
        let lora_a_t = lora_a
            .transpose_raw(-1, -2)
            .unwrap_or_else(|_| Tensor::zeros(self.lora_a_shape.as_slice()));
        let grad_base = grad_output
            .matmul_raw(base_weight)
            .unwrap_or_else(|_| Tensor::zeros(self.input_shape.as_slice()));
        let grad_through_b = grad_output
            .matmul_raw(&lora_b_t)
            .unwrap_or_else(|_| Tensor::zeros(self.input_shape.as_slice()));
        let grad_lora_path = grad_through_b
            .matmul_raw(&lora_a_t)
            .unwrap_or_else(|_| Tensor::zeros(self.input_shape.as_slice()))
            .mul_scalar_raw(self.scale);
        let grad_input = unbroadcast(
            &grad_base
                .add_raw(&grad_lora_path)
                .unwrap_or_else(|_| Tensor::zeros(self.input_shape.as_slice())),
            &self.input_shape,
        );
        let h = lora_input
            .matmul_raw(lora_a)
            .unwrap_or_else(|_| Tensor::zeros(self.lora_b_shape.as_slice()));
        let grad_lora_b = unbroadcast(
            &h.transpose_raw(-1, -2)
                .unwrap_or_else(|_| Tensor::zeros(self.lora_b_shape.as_slice()))
                .matmul_raw(grad_output)
                .unwrap_or_else(|_| Tensor::zeros(self.lora_b_shape.as_slice()))
                .mul_scalar_raw(self.scale),
            &self.lora_b_shape,
        );
        let grad_lora_a = unbroadcast(
            &lora_input
                .transpose_raw(-1, -2)
                .unwrap_or_else(|_| Tensor::zeros(self.lora_a_shape.as_slice()))
                .matmul_raw(&grad_through_b)
                .unwrap_or_else(|_| Tensor::zeros(self.lora_a_shape.as_slice()))
                .mul_scalar_raw(self.scale),
            &self.lora_a_shape,
        );
        vec![grad_input, grad_lora_a, grad_lora_b]
    }
}
