use mlautograd::{BackwardOp, Tensor};

pub(crate) struct RmsNormBackward {
    pub(crate) eps: f32,
    pub(crate) last_dim: usize,
}

impl BackwardOp for RmsNormBackward {
    fn name(&self) -> &str {
        "RmsNormBackward"
    }

    fn backward(&self, grad_output: &Tensor, saved: &[Tensor]) -> Vec<Tensor> {
        let input = &saved[0];
        let gamma = &saved[1];
        let x_data = input.to_vec();
        let g_data = grad_output.to_vec();
        let gamma_data = gamma.to_vec();
        let d = self.last_dim.max(1);
        let rows = x_data.len() / d;
        let mut grad_in = vec![0.0_f32; x_data.len()];
        let mut grad_gamma = vec![0.0_f32; d];
        for r in 0..rows {
            let start = r * d;
            let x_row = &x_data[start..start + d];
            let g_row = &g_data[start..start + d];
            let ms: f32 = x_row.iter().map(|v| v * v).sum::<f32>() / (d as f32);
            let inv_rms = 1.0 / (ms + self.eps).sqrt();
            let mut dot = 0.0_f32;
            for j in 0..d {
                let x_hat = x_row[j] * inv_rms;
                grad_gamma[j] += g_row[j] * x_hat;
                dot += g_row[j] * gamma_data[j] * x_hat;
            }
            let mean_dot = dot / (d as f32);
            for j in 0..d {
                let x_hat = x_row[j] * inv_rms;
                grad_in[start + j] = inv_rms * (g_row[j] * gamma_data[j] - x_hat * mean_dot);
            }
        }
        vec![
            Tensor::from_vec(grad_in, input.shape().to_vec()).unwrap_or_else(|_| Tensor::zeros(input.shape())),
            Tensor::from_vec(grad_gamma, gamma.shape().to_vec()).unwrap_or_else(|_| Tensor::zeros(gamma.shape())),
        ]
    }
}
