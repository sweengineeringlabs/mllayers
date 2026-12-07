use mlautograd::Tensor;

/// Response DTO for [`crate::embedding::Embedding::project_logits`].
///
/// ```compile_fail,E0451
/// use mllayer_api::embedding::ProjectLogitsEmbeddingResponse;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = ProjectLogitsEmbeddingResponse { logits: t };
/// ```
#[derive(Debug)]
pub struct ProjectLogitsEmbeddingResponse {
    logits: Tensor,
}

impl ProjectLogitsEmbeddingResponse {
    /// Creates a new logits projection response.
    pub fn new(logits: Tensor) -> Self {
        Self { logits }
    }

    /// Returns a reference to the logits tensor.
    pub fn logits(&self) -> &Tensor {
        &self.logits
    }
}
