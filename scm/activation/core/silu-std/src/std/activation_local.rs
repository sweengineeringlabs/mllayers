use mlautograd::{BackwardOp, Tensor};

pub(crate) struct SiluBackward;

impl BackwardOp for SiluBackward {
    fn name(&self) -> &str {
        "SiluBackward"
    }

    fn backward(&self, grad_output: &Tensor, saved: &[Tensor]) -> Vec<Tensor> {
        let input = &saved[0];
        let grad_input: Vec<f32> = input
            .to_vec()
            .into_iter()
            .zip(grad_output.to_vec())
            .map(|(x, g)| {
                let sig = 1.0 / (1.0 + (-x).exp());
                g * sig * (1.0 + x * (1.0 - sig))
            })
            .collect();
        vec![Tensor::from_vec(grad_input, input.shape().to_vec())
            .unwrap_or_else(|_| Tensor::zeros(input.shape()))]
    }
}
