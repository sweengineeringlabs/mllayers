use super::embedding_local::TokenEmbedding;
use mllayer_api::embedding::{
    EmbedIdsEmbeddingRequest, EmbedIdsEmbeddingResponse, Embedding, EmbeddingError,
    ProjectLogitsEmbeddingRequest, ProjectLogitsEmbeddingResponse,
};

/// Standard pure-Rust token embedding and tied LM-head projection.
pub(crate) struct StdEmbedding(pub(crate) TokenEmbedding);

impl Embedding for StdEmbedding {
    fn id(&self) -> &str {
        &self.0.id
    }

    fn vocab_size(&self) -> usize {
        self.0.vocab_size
    }

    fn d_model(&self) -> usize {
        self.0.d_model
    }

    fn weight_bytes(&self) -> usize {
        self.0.vocab_size * self.0.d_model * core::mem::size_of::<f32>()
    }

    fn embed_ids(
        &self,
        request: &EmbedIdsEmbeddingRequest<'_>,
    ) -> Result<EmbedIdsEmbeddingResponse, EmbeddingError> {
        let out = self.0.embed_ids(request.token_ids())?;
        Ok(EmbedIdsEmbeddingResponse::new(out))
    }

    fn project_logits(
        &self,
        request: &ProjectLogitsEmbeddingRequest<'_>,
    ) -> Result<ProjectLogitsEmbeddingResponse, EmbeddingError> {
        let logits = self.0.project_logits(request.hidden())?;
        Ok(ProjectLogitsEmbeddingResponse::new(logits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlautograd::Tensor;

    #[test]
    fn test_token_embedding_happy() {
        let emb = StdEmbedding(TokenEmbedding {
            id: "tok".to_owned(),
            vocab_size: 16,
            d_model: 4,
            weight: Tensor::randn([16, 4]),
        });
        assert_eq!(emb.id(), "tok");
        assert_eq!(emb.vocab_size(), 16);
        assert_eq!(emb.d_model(), 4);
        assert_eq!(emb.weight_bytes(), 16 * 4 * 4);
        let embedded = emb.embed_ids(&EmbedIdsEmbeddingRequest::new(&[1, 3])).expect("embed");
        assert_eq!(embedded.output().shape(), &[2, 4]);
        let logits = emb
            .project_logits(&ProjectLogitsEmbeddingRequest::new(embedded.output()))
            .expect("logits");
        assert_eq!(logits.logits().shape(), &[2, 16]);
    }
}
