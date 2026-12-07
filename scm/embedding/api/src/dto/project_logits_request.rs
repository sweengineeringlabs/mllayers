use mlautograd::Tensor;

/// Request DTO for [`crate::Embedding::project_logits`].
///
/// ```compile_fail,E0451
/// use embedding_api::ProjectLogitsEmbeddingRequest;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = ProjectLogitsEmbeddingRequest { hidden: &t };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct ProjectLogitsEmbeddingRequest<'a> {
    hidden: &'a Tensor,
}

impl<'a> ProjectLogitsEmbeddingRequest<'a> {
    pub fn new(hidden: &'a Tensor) -> Self { Self { hidden } }
    pub fn hidden(&self) -> &'a Tensor { self.hidden }
}
