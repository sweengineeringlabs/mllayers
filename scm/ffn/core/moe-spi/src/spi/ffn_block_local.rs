use ffn_api::FfnError;
use mlautograd::Tensor;

pub(crate) struct ExpertProj {
    pub(crate) w1: Tensor,
    pub(crate) w2: Tensor,
}

impl ExpertProj {
    pub(crate) fn forward(&self, input: &Tensor) -> Result<Tensor, FfnError> {
        let w1t = self
            .w1
            .transpose_raw(-1, -2)
            .map_err(|e| FfnError::InvalidConfig(e.to_string()))?;
        let h = input
            .matmul_raw(&w1t)
            .map_err(|e| FfnError::InvalidConfig(e.to_string()))?
            .relu_raw();
        let w2t = self
            .w2
            .transpose_raw(-1, -2)
            .map_err(|e| FfnError::InvalidConfig(e.to_string()))?;
        h.matmul_raw(&w2t)
            .map_err(|e| FfnError::InvalidConfig(e.to_string()))
    }
}
