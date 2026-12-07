use mlautograd::{BackwardOp, Tensor};

pub(crate) struct LayerNormBackward {
    pub(crate) eps: f32,
    pub(crate) last_dim: usize,
}

impl BackwardOp for LayerNormBackward {
    fn name(&self) -> &str {
        "LayerNormBackward"
    }

    fn backward(&self, grad_output: &Tensor, saved: &[Tensor]) -> Vec<Tensor> {
        let (input, x_hat, gamma) = (&saved[0], &saved[1], &saved[2]);
        let (grad_data, input_data, x_hat_data, gamma_data) =
            (grad_output.to_vec(), input.to_vec(), x_hat.to_vec(), gamma.to_vec());
        let last_dim = self.last_dim;
        let d = last_dim as f32;
        let n = input_data.len() / last_dim;
        let mut grad_input_data = vec![0.0f32; input_data.len()];
        let mut grad_gamma_data = vec![0.0f32; last_dim];
        let mut grad_beta_data = vec![0.0f32; last_dim];
        for i in 0..n {
            let start = i * last_dim;
            for j in 0..last_dim {
                grad_gamma_data[j] += grad_data[start + j] * x_hat_data[start + j];
                grad_beta_data[j] += grad_data[start + j];
            }
        }
        for i in 0..n {
            let start = i * last_dim;
            let row = &input_data[start..start + last_dim];
            let mean: f32 = row.iter().sum::<f32>() / d;
            let var: f32 = row.iter().map(|&x| (x - mean) * (x - mean)).sum::<f32>() / d;
            let inv_std = 1.0 / (var + self.eps).sqrt();
            let dx_hat: Vec<f32> = (0..last_dim).map(|j| grad_data[start + j] * gamma_data[j]).collect();
            let sum_dx_hat: f32 = dx_hat.iter().sum();
            let sum_dx_hat_x_hat: f32 =
                (0..last_dim).map(|j| dx_hat[j] * x_hat_data[start + j]).sum();
            for j in 0..last_dim {
                grad_input_data[start + j] = inv_std / d
                    * (d * dx_hat[j] - sum_dx_hat - x_hat_data[start + j] * sum_dx_hat_x_hat);
            }
        }
        vec![
            Tensor::from_vec(grad_input_data, input.shape().to_vec())
                .unwrap_or_else(|_| Tensor::zeros(input.shape())),
            Tensor::from_vec(grad_gamma_data, vec![last_dim])
                .unwrap_or_else(|_| Tensor::zeros([last_dim])),
            Tensor::from_vec(grad_beta_data, vec![last_dim])
                .unwrap_or_else(|_| Tensor::zeros([last_dim])),
        ]
    }
}
