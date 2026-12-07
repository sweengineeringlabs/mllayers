use mlautograd::Tensor;
use projection_api::{
    ProjectProjectionRequest, ProjectProjectionResponse, Projection, ProjectionError,
};

pub(crate) struct SpiProjection {
    pub(crate) weight: Tensor,
    pub(crate) bias: Tensor,
}

impl Projection for SpiProjection {
    fn id(&self) -> &str {
        "linear"
    }

    fn project(
        &self,
        request: &ProjectProjectionRequest<'_>,
    ) -> Result<ProjectProjectionResponse, ProjectionError> {
        let wt = self
            .weight
            .transpose_raw(-1, -2)
            .map_err(|e| ProjectionError::InvalidConfig(e.to_string()))?;
        let out = request
            .input()
            .matmul_raw(&wt)
            .map_err(|e| ProjectionError::InvalidConfig(e.to_string()))?
            .add_raw(&self.bias)
            .map_err(|e| ProjectionError::InvalidConfig(e.to_string()))?;
        Ok(ProjectProjectionResponse::new(out))
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![&self.weight, &self.bias]
    }
}
