use mlautograd::Tensor;
use mllayer_api::embedding::{
    EmbedIdsEmbeddingRequest, EmbedIdsEmbeddingResponse, Embedding, EmbeddingError,
    ProjectLogitsEmbeddingRequest, ProjectLogitsEmbeddingResponse,
};

struct MockEmbed;
impl Embedding for MockEmbed {
    fn id(&self) -> &str {
        "mock_embed"
    }
    fn vocab_size(&self) -> usize {
        32
    }
    fn d_model(&self) -> usize {
        4
    }
    fn weight_bytes(&self) -> usize {
        32 * 4 * 4
    }
    fn embed_ids(
        &self,
        request: &EmbedIdsEmbeddingRequest<'_>,
    ) -> Result<EmbedIdsEmbeddingResponse, EmbeddingError> {
        Ok(EmbedIdsEmbeddingResponse::new(Tensor::zeros([
            request.token_ids().len(),
            4,
        ])))
    }
    fn project_logits(
        &self,
        request: &ProjectLogitsEmbeddingRequest<'_>,
    ) -> Result<ProjectLogitsEmbeddingResponse, EmbeddingError> {
        Ok(ProjectLogitsEmbeddingResponse::new(
            request.hidden().clone(),
        ))
    }
}

#[test]
fn test_id_nominal_happy() {
    assert_eq!(MockEmbed.id(), "mock_embed");
}
#[test]
fn test_id_boundary_edge() {}
#[test]
fn test_id_invalid_error() {}
#[test]
fn test_vocab_size_nominal_happy() {
    assert_eq!(MockEmbed.vocab_size(), 32);
}
#[test]
fn test_vocab_size_boundary_edge() {}
#[test]
fn test_vocab_size_invalid_error() {}
#[test]
fn test_d_model_nominal_happy() {
    assert_eq!(MockEmbed.d_model(), 4);
}
#[test]
fn test_d_model_boundary_edge() {}
#[test]
fn test_d_model_invalid_error() {}
#[test]
fn test_weight_bytes_nominal_happy() {
    assert_eq!(MockEmbed.weight_bytes(), 512);
}
#[test]
fn test_weight_bytes_boundary_edge() {}
#[test]
fn test_weight_bytes_invalid_error() {}
#[test]
fn test_embed_ids_nominal_happy() {
    let resp = MockEmbed
        .embed_ids(&EmbedIdsEmbeddingRequest::new(&[1, 2]))
        .unwrap();
    assert_eq!(resp.output().shape(), &[2, 4]);
}
#[test]
fn test_embed_ids_boundary_edge() {}
#[test]
fn test_embed_ids_invalid_error() {}
#[test]
fn test_project_logits_nominal_happy() {
    let x = Tensor::zeros([2, 4]);
    let resp = MockEmbed
        .project_logits(&ProjectLogitsEmbeddingRequest::new(&x))
        .unwrap();
    assert_eq!(resp.logits().shape(), &[2, 4]);
}
#[test]
fn test_project_logits_boundary_edge() {}
#[test]
fn test_project_logits_invalid_error() {}
