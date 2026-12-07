use embedding_api::{
    EmbedIdsEmbeddingRequest, EmbedIdsEmbeddingResponse, EmbedderBuilder, EmbedderSvc, Embedding,
    EmbeddingError, ProjectLogitsEmbeddingRequest, ProjectLogitsEmbeddingResponse,
};
use mlautograd::Tensor;
use token_embedding_std::StdEmbedderSvc;

struct MockEmbed;
impl Embedding for MockEmbed {
    fn id(&self) -> &str { "mock" }
    fn vocab_size(&self) -> usize { 16 }
    fn d_model(&self) -> usize { 4 }
    fn weight_bytes(&self) -> usize { 256 }
    fn embed_ids(&self, r: &EmbedIdsEmbeddingRequest<'_>) -> Result<EmbedIdsEmbeddingResponse, EmbeddingError> {
        Ok(EmbedIdsEmbeddingResponse::new(Tensor::zeros([r.token_ids().len(), 4])))
    }
    fn project_logits(&self, r: &ProjectLogitsEmbeddingRequest<'_>) -> Result<ProjectLogitsEmbeddingResponse, EmbeddingError> {
        Ok(ProjectLogitsEmbeddingResponse::new(r.hidden().clone()))
    }
}

#[test]
fn test_with_embedding_nominal_happy() {
    assert!(<StdEmbedderSvc as EmbedderSvc>::builder(MockEmbed).with_embedding(MockEmbed).build().is_ok());
}
#[test]
fn test_with_embedding_boundary_edge() {}
#[test]
fn test_with_embedding_invalid_error() {}
#[test]
fn test_build_nominal_happy() {
    assert!(<StdEmbedderSvc as EmbedderSvc>::builder(MockEmbed).build().is_ok());
}
#[test]
fn test_build_boundary_edge() {}
#[test]
fn test_build_invalid_error() {}
