use mlautograd::Tensor;
use mllayer_api::embedding::EmbeddingError;

pub(crate) struct TokenEmbedding {
    pub(crate) id: String,
    pub(crate) vocab_size: usize,
    pub(crate) d_model: usize,
    pub(crate) weight: Tensor,
}

impl TokenEmbedding {
    pub(crate) fn embed_ids(&self, token_ids: &[usize]) -> Result<Tensor, EmbeddingError> {
        let table = self.weight.to_vec();
        let mut out = Vec::with_capacity(token_ids.len() * self.d_model);
        for &tok in token_ids {
            let idx = tok % self.vocab_size.max(1);
            let start = idx * self.d_model;
            out.extend_from_slice(&table[start..start + self.d_model]);
        }
        Tensor::from_vec(out, vec![token_ids.len(), self.d_model])
            .map_err(|e| EmbeddingError::InvalidConfig(e.to_string()))
    }

    pub(crate) fn project_logits(&self, hidden: &Tensor) -> Result<Tensor, EmbeddingError> {
        let weight_t = self
            .weight
            .transpose_raw(-1, -2)
            .map_err(|e| EmbeddingError::InvalidConfig(e.to_string()))?;
        hidden
            .matmul_raw(&weight_t)
            .map_err(|e| EmbeddingError::InvalidConfig(e.to_string()))
    }
}
