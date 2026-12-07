use ffn_api::FfnError;
use mlautograd::Tensor;

pub(crate) struct FfnProj {
    pub(crate) weight: Tensor,
}

impl FfnProj {
    pub(crate) fn forward(&self, input: &Tensor) -> Result<Tensor, FfnError> {
        let wt = self
            .weight
            .transpose_raw(-1, -2)
            .map_err(|e| FfnError::InvalidConfig(e.to_string()))?;
        input
            .matmul_raw(&wt)
            .map_err(|e| FfnError::InvalidConfig(e.to_string()))
    }
}
