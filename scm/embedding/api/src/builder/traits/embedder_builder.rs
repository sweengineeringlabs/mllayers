use crate::{BuilderError, EmbedderSvc, Embedding};

/// Type-state builder contract for constructing an [`EmbedderSvc`].
///
/// ```compile_fail,E0277
/// use embedding_api::EmbedderBuilder;
/// struct NotAnImpl;
/// fn f<B: EmbedderBuilder>(b: B) { let _ = b.with_embedding(NotAnImpl); }
/// ```
pub trait EmbedderBuilder: Sized {
    type Embedding: Embedding;
    type WithEmbedding<T: Embedding>: EmbedderBuilder<Embedding = T>;

    fn with_embedding<T: Embedding>(self, embedding: T) -> Self::WithEmbedding<T>;
    fn build(self) -> Result<impl EmbedderSvc, BuilderError>;
}
