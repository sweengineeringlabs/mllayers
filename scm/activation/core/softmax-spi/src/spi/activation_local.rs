use mlautograd::{BackwardOp, Tensor};

pub(crate) struct SoftmaxBackward {
    pub(crate) last_dim: usize,
}

impl BackwardOp for SoftmaxBackward {
    fn name(&self) -> &str {
        "SoftmaxBackward"
    }

    fn backward(&self, grad_output: &Tensor, saved: &[Tensor]) -> Vec<Tensor> {
        let probs = &saved[0];
        let p_data = probs.to_vec();
        let g_data = grad_output.to_vec();
        let d = self.last_dim.max(1);
        let rows = p_data.len() / d;
        let mut grad_in = vec![0.0_f32; p_data.len()];
        for r in 0..rows {
            let start = r * d;
            let dot: f32 = p_data[start..start + d]
                .iter()
                .zip(&g_data[start..start + d])
                .map(|(p, g)| p * g)
                .sum();
            for j in 0..d {
                grad_in[start + j] = p_data[start + j] * (g_data[start + j] - dot);
            }
        }
        vec![Tensor::from_vec(grad_in, probs.shape().to_vec()).unwrap_or_else(|_| Tensor::zeros(probs.shape()))]
    }
}
