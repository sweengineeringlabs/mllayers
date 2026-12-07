use super::norm_local::RmsNormBackward;
use mlautograd::{tape, TapeEntry, Tensor};
use normalization_api::{
    Norm, NormalizationError, NormalizeNormRequest, NormalizeNormResponse,
};

pub(crate) struct SpiNorm {
    pub(crate) gamma: Tensor,
    pub(crate) eps: f32,
}

impl Default for SpiNorm {
    fn default() -> Self {
        let mut gamma = Tensor::ones([4]);
        gamma.set_requires_grad(true);
        Self { gamma, eps: 1e-6 }
    }
}

impl Norm for SpiNorm {
    fn id(&self) -> &str {
        "rms_norm"
    }

    fn normalize(
        &self,
        request: &NormalizeNormRequest<'_>,
    ) -> Result<NormalizeNormResponse, NormalizationError> {
        let input = request.input();
        let shape = input.shape().to_vec();
        let last_dim = shape.last().copied().unwrap_or(0);
        if last_dim == 0 || input.numel() == 0 {
            return Err(NormalizationError::InvalidConfig(
                "rms_norm input must be non-empty".to_owned(),
            ));
        }
        if last_dim != self.gamma.numel() {
            return Err(NormalizationError::InvalidConfig(format!(
                "rms_norm expected last_dim={}, got {}",
                self.gamma.numel(),
                last_dim
            )));
        }
        let data = input.to_vec();
        let gamma = self.gamma.to_vec();
        let rows = data.len() / last_dim;
        let mut out = vec![0.0_f32; data.len()];
        for r in 0..rows {
            let start = r * last_dim;
            let row = &data[start..start + last_dim];
            let ms: f32 = row.iter().map(|&v| v * v).sum::<f32>() / (last_dim as f32);
            let inv_rms = 1.0 / (ms + self.eps).sqrt();
            for j in 0..last_dim {
                out[start + j] = gamma[j] * row[j] * inv_rms;
            }
        }
        let output = Tensor::from_vec(out, shape)
            .map_err(|e| NormalizationError::InvalidConfig(e.to_string()))?;
        if tape::is_recording() {
            tape::record_op(TapeEntry {
                backward_op: Box::new(RmsNormBackward {
                    eps: self.eps,
                    last_dim,
                }),
                output_id: output.id(),
                input_ids: vec![input.id(), self.gamma.id()],
                saved_tensors: vec![input.clone(), self.gamma.clone()],
            });
        }
        Ok(NormalizeNormResponse::new(output))
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![&self.gamma]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rms_norm_unit_rms_and_parameters() {
        let norm = SpiNorm::default();
        assert_eq!(norm.parameters().len(), 1);
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![1, 4]).expect("x");
        let y = norm.normalize(&NormalizeNormRequest::new(&x)).expect("rms").output().to_vec();
        let rms_out = (y.iter().map(|v| v * v).sum::<f32>() / 4.0).sqrt();
        assert!((rms_out - 1.0).abs() < 1e-4);
    }
}
