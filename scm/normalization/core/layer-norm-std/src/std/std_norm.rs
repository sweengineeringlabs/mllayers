use super::norm_local::LayerNormBackward;
use mlautograd::{tape, TapeEntry, Tensor};
use normalization_api::{Norm, NormalizationError, NormalizeNormRequest, NormalizeNormResponse};

pub(crate) struct StdNorm {
    pub(crate) gamma: Tensor,
    pub(crate) beta: Tensor,
    pub(crate) normalized_shape: Vec<usize>,
    pub(crate) eps: f32,
}

impl Default for StdNorm {
    fn default() -> Self {
        let mut gamma = Tensor::ones([4]);
        gamma.set_requires_grad(true);
        let mut beta = Tensor::zeros([4]);
        beta.set_requires_grad(true);
        Self {
            gamma,
            beta,
            normalized_shape: vec![4],
            eps: 1e-5,
        }
    }
}

impl Norm for StdNorm {
    fn id(&self) -> &str {
        "layer_norm"
    }

    fn normalize(
        &self,
        request: &NormalizeNormRequest<'_>,
    ) -> Result<NormalizeNormResponse, NormalizationError> {
        let input = request.input();
        let shape = input.shape().to_vec();
        if shape.is_empty() {
            return Err(NormalizationError::InvalidConfig(
                "LayerNorm requires at least 1 dimension".to_owned(),
            ));
        }
        let last_dim = shape[shape.len() - 1];
        let norm_size: usize = self.normalized_shape.iter().product();
        if last_dim != norm_size {
            return Err(NormalizationError::InvalidConfig(format!(
                "LayerNorm: last dim {last_dim} != normalized_shape product {norm_size}"
            )));
        }
        let data = input.to_vec();
        let gamma = self.gamma.to_vec();
        let beta = self.beta.to_vec();
        let n = data.len() / last_dim;
        let d = last_dim as f32;
        let mut normalized_data = vec![0.0f32; data.len()];
        let mut output_data = vec![0.0f32; data.len()];
        for i in 0..n {
            let start = i * last_dim;
            let row = &data[start..start + last_dim];
            let mean: f32 = row.iter().sum::<f32>() / d;
            let var: f32 = row.iter().map(|&x| (x - mean) * (x - mean)).sum::<f32>() / d;
            let inv_std = 1.0 / (var + self.eps).sqrt();
            for j in 0..last_dim {
                let norm_val = (row[j] - mean) * inv_std;
                normalized_data[start + j] = norm_val;
                output_data[start + j] = gamma[j] * norm_val + beta[j];
            }
        }
        let output = Tensor::from_vec(output_data, shape.clone())
            .map_err(|e| NormalizationError::InvalidConfig(e.to_string()))?;
        let normalized = Tensor::from_vec(normalized_data, shape)
            .map_err(|e| NormalizationError::InvalidConfig(e.to_string()))?;
        if tape::is_recording() {
            tape::record_op(TapeEntry {
                backward_op: Box::new(LayerNormBackward {
                    eps: self.eps,
                    last_dim,
                }),
                output_id: output.id(),
                input_ids: vec![input.id(), self.gamma.id(), self.beta.id()],
                saved_tensors: vec![input.clone(), normalized, self.gamma.clone()],
            });
        }
        Ok(NormalizeNormResponse::new(output))
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![&self.gamma, &self.beta]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_layer_norm_zero_mean_unit_var() {
        let norm = StdNorm::default();
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![1, 4]).expect("tensor");
        let y = norm.normalize(&NormalizeNormRequest::new(&x)).expect("norm").output().to_vec();
        let mean: f32 = y.iter().sum::<f32>() / 4.0;
        let var: f32 = y.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-5);
        assert!((var - 1.0).abs() < 1e-4);
    }
}
