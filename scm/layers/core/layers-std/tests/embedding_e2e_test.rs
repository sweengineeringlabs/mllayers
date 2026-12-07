use mlautograd::Tensor;
use mllayer_api::embedding::{
    EmbedIdsEmbeddingRequest, EmbedIdsEmbeddingResponse, Embedding, EmbeddingError,
    ProjectLogitsEmbeddingRequest, ProjectLogitsEmbeddingResponse,
};

struct E2eEmbedding;
impl Embedding for E2eEmbedding {
    fn id(&self) -> &str { "e2e_embedding" }
    fn vocab_size(&self) -> usize { 16 }
    fn d_model(&self) -> usize { 4 }
    fn weight_bytes(&self) -> usize { 256 }
    fn embed_ids(&self, request: &EmbedIdsEmbeddingRequest<'_>) -> Result<EmbedIdsEmbeddingResponse, EmbeddingError> {
        if request.token_ids().is_empty() {
            return Err(EmbeddingError::InvalidConfig("empty ids".to_owned()));
        }
        Ok(EmbedIdsEmbeddingResponse::new(Tensor::zeros([request.token_ids().len(), 4])))
    }
    fn project_logits(&self, request: &ProjectLogitsEmbeddingRequest<'_>) -> Result<ProjectLogitsEmbeddingResponse, EmbeddingError> {
        if request.hidden().numel() == 0 {
            return Err(EmbeddingError::InvalidConfig("empty hidden".to_owned()));
        }
        Ok(ProjectLogitsEmbeddingResponse::new(request.hidden().clone()))
    }
}

#[test]
fn test_embed_ids_nominal_happy() {
    let resp = E2eEmbedding.embed_ids(&EmbedIdsEmbeddingRequest::new(&[1, 2])).expect("embed");
    assert_eq!(resp.output().shape(), &[2, 4]);
}
#[test]
fn test_embed_ids_boundary_edge() {
    let resp = E2eEmbedding.embed_ids(&EmbedIdsEmbeddingRequest::new(&[0])).expect("embed");
    assert_eq!(resp.output().shape(), &[1, 4]);
}
#[test]
fn test_embed_ids_invalid_error() {
    assert!(E2eEmbedding.embed_ids(&EmbedIdsEmbeddingRequest::new(&[])).is_err());
}

#[test]
fn test_project_logits_nominal_happy() {
    let x = Tensor::zeros([2, 4]);
    let resp = E2eEmbedding.project_logits(&ProjectLogitsEmbeddingRequest::new(&x)).expect("logits");
    assert_eq!(resp.logits().shape(), &[2, 4]);
}
#[test]
fn test_project_logits_boundary_edge() {
    let x = Tensor::zeros([1, 4]);
    let resp = E2eEmbedding.project_logits(&ProjectLogitsEmbeddingRequest::new(&x)).expect("logits");
    assert_eq!(resp.logits().shape(), &[1, 4]);
}
#[test]
fn test_project_logits_invalid_error() {
    let x = Tensor::zeros([0]);
    assert!(E2eEmbedding.project_logits(&ProjectLogitsEmbeddingRequest::new(&x)).is_err());
}
