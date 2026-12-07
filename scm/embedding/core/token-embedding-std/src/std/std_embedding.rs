use embedding_api::{
    EmbedIdsEmbeddingRequest, EmbedIdsEmbeddingResponse, Embedding, EmbeddingError,
    ProjectLogitsEmbeddingRequest, ProjectLogitsEmbeddingResponse,
};
use mlautograd::Tensor;

pub(crate) struct StdEmbedding {
    pub(crate) id: String,
    pub(crate) vocab_size: usize,
    pub(crate) d_model: usize,
    pub(crate) weight: Tensor,
}

impl Default for StdEmbedding {
    fn default() -> Self {
        let (vocab_size, d_model) = (16, 4);
        let scale = 1.0 / (d_model.max(1) as f32).sqrt();
        let mut weight = Tensor::randn([vocab_size, d_model]).mul_scalar_raw(scale);
        weight.set_requires_grad(true);
        Self {
            id: "token".to_owned(),
            vocab_size,
            d_model,
            weight,
        }
    }
}

impl Embedding for StdEmbedding {
    fn id(&self) -> &str {
        &self.id
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn d_model(&self) -> usize {
        self.d_model
    }

    fn weight_bytes(&self) -> usize {
        self.vocab_size * self.d_model * core::mem::size_of::<f32>()
    }

    fn embed_ids(
        &self,
        request: &EmbedIdsEmbeddingRequest<'_>,
    ) -> Result<EmbedIdsEmbeddingResponse, EmbeddingError> {
        let table = self.weight.to_vec();
        let token_ids = request.token_ids();
        let mut out = Vec::with_capacity(token_ids.len() * self.d_model);
        for &tok in token_ids {
            let idx = tok % self.vocab_size.max(1);
            let start = idx * self.d_model;
            out.extend_from_slice(&table[start..start + self.d_model]);
        }
        let tensor = Tensor::from_vec(out, vec![token_ids.len(), self.d_model])
            .map_err(|e| EmbeddingError::InvalidConfig(e.to_string()))?;
        Ok(EmbedIdsEmbeddingResponse::new(tensor))
    }

    fn project_logits(
        &self,
        request: &ProjectLogitsEmbeddingRequest<'_>,
    ) -> Result<ProjectLogitsEmbeddingResponse, EmbeddingError> {
        let weight_t = self
            .weight
            .transpose_raw(-1, -2)
            .map_err(|e| EmbeddingError::InvalidConfig(e.to_string()))?;
        let logits = request
            .hidden()
            .matmul_raw(&weight_t)
            .map_err(|e| EmbeddingError::InvalidConfig(e.to_string()))?;
        Ok(ProjectLogitsEmbeddingResponse::new(logits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_token_embedding_roundtrip_shapes() {
        let emb = StdEmbedding::default();
        let h = emb.embed_ids(&EmbedIdsEmbeddingRequest::new(&[0, 3])).expect("embed");
        assert_eq!(h.output().shape(), &[2, 4]);
        let logits = emb.project_logits(&ProjectLogitsEmbeddingRequest::new(h.output())).expect("logits");
        assert_eq!(logits.logits().shape(), &[2, 16]);
    }
}
