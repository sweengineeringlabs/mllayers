use super::norm_local::{BatchNorm1dBackward, BatchNorm1dState};
use mlautograd::{tape, TapeEntry, Tensor};
use normalization_api::{Norm, NormalizationError, NormalizeNormRequest, NormalizeNormResponse};
use std::sync::Mutex;

pub(crate) struct SpiNorm {
    pub(crate) gamma: Tensor,
    pub(crate) beta: Tensor,
    pub(crate) state: Mutex<BatchNorm1dState>,
    pub(crate) num_features: usize,
    pub(crate) eps: f32,
    pub(crate) momentum: f32,
}

impl Default for SpiNorm {
    fn default() -> Self {
        let num_features = 4;
        let mut gamma = Tensor::ones([num_features]);
        gamma.set_requires_grad(true);
        let mut beta = Tensor::zeros([num_features]);
        beta.set_requires_grad(true);
        Self {
            gamma,
            beta,
            state: Mutex::new(BatchNorm1dState {
                running_mean: vec![0.0; num_features],
                running_var: vec![1.0; num_features],
                training: true,
            }),
            num_features,
            eps: 1e-5,
            momentum: 0.1,
        }
    }
}

impl Norm for SpiNorm {
    fn id(&self) -> &str {
        "batch_norm1d"
    }

    fn normalize(
        &self,
        request: &NormalizeNormRequest<'_>,
    ) -> Result<NormalizeNormResponse, NormalizationError> {
        let input = request.input();
        let shape = input.shape().to_vec();
        let ndim = shape.len();
        if ndim != 2 && ndim != 3 {
            return Err(NormalizationError::InvalidConfig(format!(
                "BatchNorm1d: expected 2D or 3D input, got {ndim}D"
            )));
        }
        let (batch_size, channels) = (shape[0], shape[1]);
        if channels != self.num_features {
            return Err(NormalizationError::InvalidConfig(format!(
                "BatchNorm1d: expected {} features, got {channels}",
                self.num_features
            )));
        }
        let spatial_size = if ndim == 3 { shape[2] } else { 1 };
        let count_f = (batch_size * spatial_size) as f32;
        let data = input.to_vec();
        let gamma_data = self.gamma.to_vec();
        let beta_data = self.beta.to_vec();
        let mut output_data = vec![0.0f32; data.len()];
        let mut x_hat_data = vec![0.0f32; data.len()];
        let mut batch_mean = vec![0.0f32; channels];
        let mut batch_var_eps = vec![0.0f32; channels];
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.training {
            for c in 0..channels {
                let mut sum = 0.0f32;
                for b in 0..batch_size {
                    for s in 0..spatial_size {
                        sum += data[b * channels * spatial_size + c * spatial_size + s];
                    }
                }
                batch_mean[c] = sum / count_f;
                let mut sum_sq = 0.0f32;
                for b in 0..batch_size {
                    for s in 0..spatial_size {
                        let diff = data[b * channels * spatial_size + c * spatial_size + s] - batch_mean[c];
                        sum_sq += diff * diff;
                    }
                }
                let batch_var = sum_sq / count_f;
                batch_var_eps[c] = batch_var + self.eps;
                guard.running_mean[c] = (1.0 - self.momentum) * guard.running_mean[c] + self.momentum * batch_mean[c];
                guard.running_var[c] = (1.0 - self.momentum) * guard.running_var[c] + self.momentum * batch_var;
            }
        } else {
            for c in 0..channels {
                batch_mean[c] = guard.running_mean[c];
                batch_var_eps[c] = guard.running_var[c] + self.eps;
            }
        }
        drop(guard);
        for c in 0..channels {
            let inv_std = 1.0 / batch_var_eps[c].sqrt();
            for b in 0..batch_size {
                for s in 0..spatial_size {
                    let idx = b * channels * spatial_size + c * spatial_size + s;
                    let norm_val = (data[idx] - batch_mean[c]) * inv_std;
                    x_hat_data[idx] = norm_val;
                    output_data[idx] = gamma_data[c] * norm_val + beta_data[c];
                }
            }
        }
        let output = Tensor::from_vec(output_data, shape.clone())
            .map_err(|e| NormalizationError::InvalidConfig(e.to_string()))?;
        let x_hat = Tensor::from_vec(x_hat_data, shape)
            .map_err(|e| NormalizationError::InvalidConfig(e.to_string()))?;
        if tape::is_recording() {
            tape::record_op(TapeEntry {
                backward_op: Box::new(BatchNorm1dBackward {
                    num_features: self.num_features,
                    batch_var_eps,
                    batch_size,
                    spatial_size,
                }),
                output_id: output.id(),
                input_ids: vec![input.id(), self.gamma.id(), self.beta.id()],
                saved_tensors: vec![input.clone(), x_hat, self.gamma.clone()],
            });
        }
        Ok(NormalizeNormResponse::new(output))
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![&self.gamma, &self.beta]
    }
}
