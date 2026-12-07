use attention_api::AttentionError;
use mlautograd::Tensor;

pub(crate) struct Proj {
    pub(crate) weight: Tensor,
    pub(crate) bias: Tensor,
}

impl Proj {
    pub(crate) fn forward(&self, input: &Tensor) -> Result<Tensor, AttentionError> {
        let wt = self
            .weight
            .transpose_raw(-1, -2)
            .map_err(|e| AttentionError::InvalidConfig(e.to_string()))?;
        input
            .matmul_raw(&wt)
            .map_err(|e| AttentionError::InvalidConfig(e.to_string()))?
            .add_raw(&self.bias)
            .map_err(|e| AttentionError::InvalidConfig(e.to_string()))
    }
}

pub(crate) struct KvState {
    pub(crate) keys: Vec<Vec<f32>>,
    pub(crate) vals: Vec<Vec<f32>>,
    pub(crate) dim: usize,
}
