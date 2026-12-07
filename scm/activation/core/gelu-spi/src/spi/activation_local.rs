use mlautograd::{BackwardOp, Tensor};

pub(crate) struct GeluBackward;

impl BackwardOp for GeluBackward {
    fn name(&self) -> &str {
        "GeluBackward"
    }

    fn backward(&self, grad_output: &Tensor, saved: &[Tensor]) -> Vec<Tensor> {
        let input = &saved[0];
        let sqrt_2_over_pi = (2.0_f32 / std::f32::consts::PI).sqrt();
        let grad_input: Vec<f32> = input
            .to_vec()
            .into_iter()
            .zip(grad_output.to_vec())
            .map(|(x, g)| {
                let inner = sqrt_2_over_pi * (x + 0.044715 * x * x * x);
                let tanh_inner = inner.tanh();
                let sech2 = 1.0 - tanh_inner * tanh_inner;
                let d_inner = sqrt_2_over_pi * (1.0 + 3.0 * 0.044715 * x * x);
                g * (0.5 * (1.0 + tanh_inner) + 0.5 * x * sech2 * d_inner)
            })
            .collect();
        vec![Tensor::from_vec(grad_input, input.shape().to_vec())
            .unwrap_or_else(|_| Tensor::zeros(input.shape()))]
    }
}
