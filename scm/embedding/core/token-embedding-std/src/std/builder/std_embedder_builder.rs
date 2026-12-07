use super::super::svc::StdEmbedderSvc;
use embedding_api::{BuilderError, EmbedderBuilder, EmbedderSvc, Embedding};

pub(crate) struct StdEmbedderBuilder<E> {
    embedding: E,
}

impl<E: Embedding> From<E> for StdEmbedderBuilder<E> {
    fn from(embedding: E) -> Self {
        Self { embedding }
    }
}

impl<E: Embedding> EmbedderBuilder for StdEmbedderBuilder<E> {
    type Embedding = E;
    type WithEmbedding<T: Embedding> = StdEmbedderBuilder<T>;

    fn with_embedding<T: Embedding>(self, embedding: T) -> Self::WithEmbedding<T> {
        StdEmbedderBuilder { embedding }
    }

    fn build(self) -> Result<impl EmbedderSvc, BuilderError> {
        Ok(StdEmbedderSvc::from(self.embedding))
    }
}
