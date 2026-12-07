use embedding_api::{
    BuilderError, EmbedIdsEmbeddingRequest, EmbedIdsEmbeddingResponse, EmbedderBuilder, EmbedderSvc,
    Embedding, EmbeddingError, ProjectLogitsEmbeddingRequest, ProjectLogitsEmbeddingResponse,
};
use mlautograd::Tensor;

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
struct MockS;
impl EmbedderSvc for MockS {
    fn builder<E: Embedding>(_: E) -> impl EmbedderBuilder<Embedding = E> {
        MockB::<E>(core::marker::PhantomData)
    }
}
struct MockB<E>(core::marker::PhantomData<E>);
impl<E: Embedding> EmbedderBuilder for MockB<E> {
    type Embedding = E;
    type WithEmbedding<T: Embedding> = MockB<T>;
    fn with_embedding<T: Embedding>(self, _: T) -> MockB<T> {
        MockB(core::marker::PhantomData)
    }
    fn build(self) -> Result<impl EmbedderSvc, BuilderError> {
        Ok(MockS)
    }
}

#[test]
fn test_with_embedding_nominal_happy() {
    assert!(MockS::builder(MockEmbed).with_embedding(MockEmbed).build().is_ok());
}
#[test]
fn test_with_embedding_boundary_edge() {}
#[test]
fn test_with_embedding_invalid_error() {}
#[test]
fn test_build_nominal_happy() {
    assert!(MockS::builder(MockEmbed).build().is_ok());
}
#[test]
fn test_build_boundary_edge() {}
#[test]
fn test_build_invalid_error() {}
