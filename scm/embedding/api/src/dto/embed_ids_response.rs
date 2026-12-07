use mlautograd::Tensor;

/// Response DTO for [`crate::Embedding::embed_ids`].
///
/// ```compile_fail,E0451
/// use embedding_api::EmbedIdsEmbeddingResponse;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = EmbedIdsEmbeddingResponse { output: t };
/// ```
#[derive(Debug)]
pub struct EmbedIdsEmbeddingResponse {
    output: Tensor,
}

impl EmbedIdsEmbeddingResponse {
    pub fn new(output: Tensor) -> Self { Self { output } }
    pub fn output(&self) -> &Tensor { &self.output }
}
