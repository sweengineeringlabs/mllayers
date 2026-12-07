use super::super::builder::StdEmbedderBuilder;
use super::super::std_embedding::StdEmbedding;
use embedding_api::{EmbedderBuilder, EmbedderSvc, Embedding};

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
