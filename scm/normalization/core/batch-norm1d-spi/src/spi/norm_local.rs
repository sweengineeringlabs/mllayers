use mlautograd::{BackwardOp, Tensor};

pub(crate) struct BatchNorm1dState {
    pub(crate) running_mean: Vec<f32>,
    pub(crate) running_var: Vec<f32>,
    pub(crate) training: bool,
}

pub(crate) struct BatchNorm1dBackward {
    pub(crate) num_features: usize,
    pub(crate) batch_var_eps: Vec<f32>,
    pub(crate) batch_size: usize,
    pub(crate) spatial_size: usize,
}

impl BackwardOp for BatchNorm1dBackward {
    fn name(&self) -> &str {
        "BatchNorm1dBackward"
    }

    fn backward(&self, grad_output: &Tensor, saved: &[Tensor]) -> Vec<Tensor> {
        let (input, x_hat, gamma) = (&saved[0], &saved[1], &saved[2]);
        let (grad_data, x_hat_data, gamma_data) =
            (grad_output.to_vec(), x_hat.to_vec(), gamma.to_vec());
        let (channels, batch_size, spatial_size) =
            (self.num_features, self.batch_size, self.spatial_size);
        let count_f = (batch_size * spatial_size) as f32;
        let mut grad_input_data = vec![0.0f32; grad_data.len()];
        let mut grad_gamma_data = vec![0.0f32; channels];
        let mut grad_beta_data = vec![0.0f32; channels];
        for c in 0..channels {
            let inv_std = 1.0 / self.batch_var_eps[c].sqrt();
            let g = gamma_data[c];
            let mut sum_dx_hat = 0.0f32;
            let mut sum_dx_hat_x_hat = 0.0f32;
            for b in 0..batch_size {
                for s in 0..spatial_size {
                    let idx = b * channels * spatial_size + c * spatial_size + s;
                    grad_beta_data[c] += grad_data[idx];
                    grad_gamma_data[c] += grad_data[idx] * x_hat_data[idx];
                    let dx_hat = grad_data[idx] * g;
                    sum_dx_hat += dx_hat;
                    sum_dx_hat_x_hat += dx_hat * x_hat_data[idx];
                }
            }
            for b in 0..batch_size {
                for s in 0..spatial_size {
                    let idx = b * channels * spatial_size + c * spatial_size + s;
                    let dx_hat = grad_data[idx] * g;
                    grad_input_data[idx] = inv_std / count_f
                        * (count_f * dx_hat - sum_dx_hat - x_hat_data[idx] * sum_dx_hat_x_hat);
                }
            }
        }
        vec![
            Tensor::from_vec(grad_input_data, input.shape().to_vec())
                .unwrap_or_else(|_| Tensor::zeros(input.shape())),
            Tensor::from_vec(grad_gamma_data, vec![channels])
                .unwrap_or_else(|_| Tensor::zeros([channels])),
            Tensor::from_vec(grad_beta_data, vec![channels])
                .unwrap_or_else(|_| Tensor::zeros([channels])),
        ]
    }
}
