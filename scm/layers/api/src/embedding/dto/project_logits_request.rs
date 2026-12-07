use mlautograd::Tensor;

/// Request DTO for [`crate::embedding::Embedding::project_logits`].
///
/// ```compile_fail,E0451
/// use mllayer_api::embedding::ProjectLogitsEmbeddingRequest;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = ProjectLogitsEmbeddingRequest { hidden: &t };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct ProjectLogitsEmbeddingRequest<'a> {
    hidden: &'a Tensor,
}

impl<'a> ProjectLogitsEmbeddingRequest<'a> {
    /// Creates a new logits projection request.
    pub fn new(hidden: &'a Tensor) -> Self {
        Self { hidden }
    }

    /// Returns the hidden-state tensor.
    pub fn hidden(&self) -> &'a Tensor {
        self.hidden
    }
}
