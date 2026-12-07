use super::projection_local::LinearBackward;
use mlautograd::{tape, TapeEntry, Tensor};
use projection_api::{
    ProjectProjectionRequest, ProjectProjectionResponse, Projection, ProjectionError,
};

pub(crate) struct StdProjection {
    pub(crate) weight: Tensor,
    pub(crate) bias: Tensor,
}

impl Default for StdProjection {
    fn default() -> Self {
        let (in_features, out_features) = (4, 4);
        let scale = (6.0_f32 / (in_features + out_features) as f32).sqrt();
        let mut weight = Tensor::randn([out_features, in_features]).mul_scalar_raw(scale);
        weight.set_requires_grad(true);
        let mut bias = Tensor::zeros([out_features]);
        bias.set_requires_grad(true);
        Self { weight, bias }
    }
}

impl Projection for StdProjection {
    fn id(&self) -> &str {
        "linear"
    }

    fn project(
        &self,
        request: &ProjectProjectionRequest<'_>,
    ) -> Result<ProjectProjectionResponse, ProjectionError> {
        let input = request.input();
        let weight_t = self
            .weight
            .transpose_raw(-1, -2)
            .map_err(|e| ProjectionError::InvalidConfig(e.to_string()))?;
        let matmul_result = input
            .matmul_raw(&weight_t)
            .map_err(|e| ProjectionError::InvalidConfig(e.to_string()))?;
        let output = matmul_result
            .add_raw(&self.bias)
            .map_err(|e| ProjectionError::InvalidConfig(e.to_string()))?;
        if tape::is_recording() {
            tape::record_op(TapeEntry {
                backward_op: Box::new(LinearBackward {
                    input_shape: input.shape().to_vec(),
                    weight_shape: self.weight.shape().to_vec(),
                    bias_shape: self.bias.shape().to_vec(),
                }),
                output_id: output.id(),
                input_ids: vec![input.id(), self.weight.id(), self.bias.id()],
                saved_tensors: vec![input.clone(), self.weight.clone()],
            });
        }
        Ok(ProjectProjectionResponse::new(output))
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![&self.weight, &self.bias]
    }
}
