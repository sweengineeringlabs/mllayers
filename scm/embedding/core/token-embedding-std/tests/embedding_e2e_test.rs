use embedding_api::{
    EmbedIdsEmbeddingRequest, EmbedIdsEmbeddingResponse, Embedding, EmbeddingError,
    ProjectLogitsEmbeddingRequest, ProjectLogitsEmbeddingResponse,
};
use mlautograd::Tensor;

struct E2eEmbed;
impl Embedding for E2eEmbed {
    fn id(&self) -> &str { "e2e_embed" }
    fn vocab_size(&self) -> usize { 16 }
    fn d_model(&self) -> usize { 4 }
    fn weight_bytes(&self) -> usize { 256 }
    fn embed_ids(&self, r: &EmbedIdsEmbeddingRequest<'_>) -> Result<EmbedIdsEmbeddingResponse, EmbeddingError> {
        if r.token_ids().is_empty() {
            return Err(EmbeddingError::InvalidConfig("empty".to_owned()));
        }
        Ok(EmbedIdsEmbeddingResponse::new(Tensor::zeros([r.token_ids().len(), 4])))
    }
    fn project_logits(&self, r: &ProjectLogitsEmbeddingRequest<'_>) -> Result<ProjectLogitsEmbeddingResponse, EmbeddingError> {
        if r.hidden().numel() == 0 {
            return Err(EmbeddingError::InvalidConfig("empty".to_owned()));
        }
        Ok(ProjectLogitsEmbeddingResponse::new(r.hidden().clone()))
    }
}

#[test]
fn test_embed_ids_nominal_happy() {
    assert_eq!(E2eEmbed.embed_ids(&EmbedIdsEmbeddingRequest::new(&[1, 2])).unwrap().output().shape(), &[2, 4]);
}
#[test]
fn test_embed_ids_boundary_edge() {
    assert_eq!(E2eEmbed.embed_ids(&EmbedIdsEmbeddingRequest::new(&[0])).unwrap().output().shape(), &[1, 4]);
}
#[test]
fn test_embed_ids_invalid_error() {
    assert!(E2eEmbed.embed_ids(&EmbedIdsEmbeddingRequest::new(&[])).is_err());
}
#[test]
fn test_project_logits_nominal_happy() {
    let x = Tensor::zeros([2, 4]);
    assert_eq!(E2eEmbed.project_logits(&ProjectLogitsEmbeddingRequest::new(&x)).unwrap().logits().shape(), &[2, 4]);
}
#[test]
fn test_project_logits_boundary_edge() {
    let x = Tensor::zeros([1, 4]);
    assert_eq!(E2eEmbed.project_logits(&ProjectLogitsEmbeddingRequest::new(&x)).unwrap().logits().shape(), &[1, 4]);
}
#[test]
fn test_project_logits_invalid_error() {
    let x = Tensor::zeros([0]);
    assert!(E2eEmbed.project_logits(&ProjectLogitsEmbeddingRequest::new(&x)).is_err());
}
