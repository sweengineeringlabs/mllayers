use mlautograd::Tensor;

/// Response DTO for [`crate::Embedding::project_logits`].
///
/// ```compile_fail,E0451
/// use embedding_api::ProjectLogitsEmbeddingResponse;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = ProjectLogitsEmbeddingResponse { logits: t };
/// ```
#[derive(Debug)]
pub struct ProjectLogitsEmbeddingResponse {
    logits: Tensor,
}

impl ProjectLogitsEmbeddingResponse {
    pub fn new(logits: Tensor) -> Self { Self { logits } }
    pub fn logits(&self) -> &Tensor { &self.logits }
}
