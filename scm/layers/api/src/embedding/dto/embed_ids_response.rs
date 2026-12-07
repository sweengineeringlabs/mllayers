use mlautograd::Tensor;

/// Response DTO for [`crate::embedding::Embedding::embed_ids`].
///
/// ```compile_fail,E0451
/// use mllayer_api::embedding::EmbedIdsEmbeddingResponse;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = EmbedIdsEmbeddingResponse { output: t };
/// ```
#[derive(Debug)]
pub struct EmbedIdsEmbeddingResponse {
    output: Tensor,
}

impl EmbedIdsEmbeddingResponse {
    /// Creates a new embedding output response.
    pub fn new(output: Tensor) -> Self {
        Self { output }
    }

    /// Returns a reference to the embedded tensor.
    pub fn output(&self) -> &Tensor {
        &self.output
    }
}
