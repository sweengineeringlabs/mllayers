use super::super::dto::{
    EmbedIdsEmbeddingRequest, EmbedIdsEmbeddingResponse, ProjectLogitsEmbeddingRequest,
    ProjectLogitsEmbeddingResponse,
};
use super::super::error::EmbeddingError;

/// Swappable token embedding and LM-head projection contract.
pub trait Embedding: Send + Sync {
    /// Returns the unique identifier for this embedding strategy.
    fn id(&self) -> &str;

    /// Returns the vocabulary size.
    fn vocab_size(&self) -> usize;

    /// Returns the embedding dimension.
    fn d_model(&self) -> usize;

    /// Returns the memory footprint of the embedding weights in bytes.
    fn weight_bytes(&self) -> usize;

    /// Embeds a slice of token IDs into a hidden-state tensor.
    fn embed_ids(
        &self,
        request: &EmbedIdsEmbeddingRequest<'_>,
    ) -> Result<EmbedIdsEmbeddingResponse, EmbeddingError>;

    /// Projects a hidden-state tensor to vocabulary logits.
    fn project_logits(
        &self,
        request: &ProjectLogitsEmbeddingRequest<'_>,
    ) -> Result<ProjectLogitsEmbeddingResponse, EmbeddingError>;
}
