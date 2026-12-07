use super::projection_local::LoraLinearBackward;
use mlautograd::{tape, TapeEntry, Tensor};
use projection_api::{
    ProjectProjectionRequest, ProjectProjectionResponse, Projection, ProjectionError,
};

pub(crate) struct SpiProjection {
    pub(crate) base_weight: Tensor,
    pub(crate) base_bias: Option<Tensor>,
    pub(crate) lora_a: Tensor,
    pub(crate) lora_b: Tensor,
    pub(crate) scale: f32,
}

impl Default for SpiProjection {
    fn default() -> Self {
        let (in_features, out_features, r, alpha) = (4, 4, 2, 2.0);
        let xavier_scale = (6.0_f32 / (in_features + out_features) as f32).sqrt();
        let mut base_weight = Tensor::randn([out_features, in_features]).mul_scalar_raw(xavier_scale);
        base_weight.set_requires_grad(false);
        let mut base_bias = Tensor::zeros([out_features]);
        base_bias.set_requires_grad(false);
        let a_scale = (2.0_f32 / in_features as f32).sqrt();
        let mut lora_a = Tensor::randn([in_features, r]).mul_scalar_raw(a_scale);
        lora_a.set_requires_grad(true);
        let mut lora_b = Tensor::zeros([r, out_features]);
        lora_b.set_requires_grad(true);
        Self {
            base_weight,
            base_bias: Some(base_bias),
            lora_a,
            lora_b,
            scale: alpha / r as f32,
        }
    }
}

impl Projection for SpiProjection {
    fn id(&self) -> &str {
        "lora_linear"
    }

    fn project(
        &self,
        request: &ProjectProjectionRequest<'_>,
    ) -> Result<ProjectProjectionResponse, ProjectionError> {
        let input = request.input();
        let weight_t = self
            .base_weight
            .transpose_raw(-1, -2)
            .map_err(|e| ProjectionError::InvalidConfig(e.to_string()))?;
        let mut base_out = input
            .matmul_raw(&weight_t)
            .map_err(|e| ProjectionError::InvalidConfig(e.to_string()))?;
        if let Some(ref bias) = self.base_bias {
            base_out = base_out
                .add_raw(bias)
                .map_err(|e| ProjectionError::InvalidConfig(e.to_string()))?;
        }
        let h = input
            .matmul_raw(&self.lora_a)
            .map_err(|e| ProjectionError::InvalidConfig(e.to_string()))?;
        let lora_out = h
            .matmul_raw(&self.lora_b)
            .map_err(|e| ProjectionError::InvalidConfig(e.to_string()))?
            .mul_scalar_raw(self.scale);
        let output = base_out
            .add_raw(&lora_out)
            .map_err(|e| ProjectionError::InvalidConfig(e.to_string()))?;
        if tape::is_recording() {
            tape::record_op(TapeEntry {
                backward_op: Box::new(LoraLinearBackward {
                    input_shape: input.shape().to_vec(),
                    lora_a_shape: self.lora_a.shape().to_vec(),
                    lora_b_shape: self.lora_b.shape().to_vec(),
                    scale: self.scale,
                }),
                output_id: output.id(),
                input_ids: vec![input.id(), self.lora_a.id(), self.lora_b.id()],
                saved_tensors: vec![
                    input.clone(),
                    self.base_weight.clone(),
                    self.lora_a.clone(),
                    self.lora_b.clone(),
                ],
            });
        }
        Ok(ProjectProjectionResponse::new(output))
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![&self.lora_a, &self.lora_b]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlautograd::BackwardOp;

    #[test]
    fn test_lora_linear_forward_and_backward_op() {
        let lora = SpiProjection::default();
        let x = Tensor::from_vec(vec![1.0, -1.0, 0.5, 2.0], vec![1, 4]).expect("x");
        let out = lora.project(&ProjectProjectionRequest::new(&x)).expect("proj").output().clone();
        assert_eq!(out.shape(), &[1, 4]);
        assert!(out.to_vec().iter().all(|v| v.is_finite()));

        let bwd = LoraLinearBackward {
            input_shape: vec![1, 4],
            lora_a_shape: vec![4, 2],
            lora_b_shape: vec![2, 4],
            scale: lora.scale,
        };
        let grad_out = Tensor::ones([1, 4]);
        let grads = bwd.backward(
            &grad_out,
            &[x, lora.base_weight.clone(), lora.lora_a.clone(), lora.lora_b.clone()],
        );
        assert_eq!(grads.len(), 3);
        assert_eq!(grads[0].shape(), &[1, 4]);
        assert_eq!(grads[1].shape(), &[4, 2]);
        assert_eq!(grads[2].shape(), &[2, 4]);
    }
}
