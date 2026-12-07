use crate::{
    EmbedIdsEmbeddingRequest, EmbedIdsEmbeddingResponse, EmbeddingError,
    ProjectLogitsEmbeddingRequest, ProjectLogitsEmbeddingResponse,
};

/// Swappable token embedding and LM-head projection contract.
pub trait Embedding: Send + Sync {
    fn id(&self) -> &str;
    fn vocab_size(&self) -> usize;
    fn d_model(&self) -> usize;
    fn weight_bytes(&self) -> usize;
    fn embed_ids(
        &self,
        request: &EmbedIdsEmbeddingRequest<'_>,
    ) -> Result<EmbedIdsEmbeddingResponse, EmbeddingError>;
    fn project_logits(
        &self,
        request: &ProjectLogitsEmbeddingRequest<'_>,
    ) -> Result<ProjectLogitsEmbeddingResponse, EmbeddingError>;
}
