/// Request DTO for [`crate::embedding::Embedding::embed_ids`].
///
/// ```compile_fail,E0451
/// use mllayer_api::embedding::EmbedIdsEmbeddingRequest;
/// let _ = EmbedIdsEmbeddingRequest { token_ids: &[0, 1] };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct EmbedIdsEmbeddingRequest<'a> {
    token_ids: &'a [usize],
}

impl<'a> EmbedIdsEmbeddingRequest<'a> {
    /// Creates a new token-id embedding request.
    pub fn new(token_ids: &'a [usize]) -> Self {
        Self { token_ids }
    }

    /// Returns the token IDs slice.
    pub fn token_ids(&self) -> &'a [usize] {
        self.token_ids
    }
}
