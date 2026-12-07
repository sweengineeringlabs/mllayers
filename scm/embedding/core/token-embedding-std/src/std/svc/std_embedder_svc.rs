use super::super::builder::StdEmbedderBuilder;
use super::super::std_embedding::StdEmbedding;
use embedding_api::{
    EmbedIdsEmbeddingRequest, EmbedIdsEmbeddingResponse, EmbedderBuilder, EmbedderSvc, Embedding,
    EmbeddingError, ProjectLogitsEmbeddingRequest, ProjectLogitsEmbeddingResponse,
};

/// Standard TokenEmbedding service entrypoint.
pub struct StdEmbedderSvc<E = ()> {
    _embedding: E,
    _default: StdEmbedding,
}

impl<E> From<E> for StdEmbedderSvc<E> {
    fn from(embedding: E) -> Self {
        Self {
            _embedding: embedding,
            _default: StdEmbedding::default(),
        }
    }
}

impl Default for StdEmbedderSvc<()> {
    fn default() -> Self {
        Self {
            _embedding: (),
            _default: StdEmbedding::default(),
        }
    }
}

impl<E> EmbedderSvc for StdEmbedderSvc<E> {
    fn builder<T: Embedding>(embedding: T) -> impl EmbedderBuilder<Embedding = T> {
        StdEmbedderBuilder::from(embedding)
    }
}

impl Embedding for StdEmbedderSvc<()> {
    fn id(&self) -> &str {
        self._default.id()
    }

    fn vocab_size(&self) -> usize {
        self._default.vocab_size()
    }

    fn d_model(&self) -> usize {
        self._default.d_model()
    }

    fn weight_bytes(&self) -> usize {
        self._default.weight_bytes()
    }

    fn embed_ids(
        &self,
        request: &EmbedIdsEmbeddingRequest<'_>,
    ) -> Result<EmbedIdsEmbeddingResponse, EmbeddingError> {
        self._default.embed_ids(request)
    }

    fn project_logits(
        &self,
        request: &ProjectLogitsEmbeddingRequest<'_>,
    ) -> Result<ProjectLogitsEmbeddingResponse, EmbeddingError> {
        self._default.project_logits(request)
    }
}
