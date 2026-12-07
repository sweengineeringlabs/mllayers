/// Request DTO for [`crate::Embedding::embed_ids`].
///
/// ```compile_fail,E0451
/// use embedding_api::EmbedIdsEmbeddingRequest;
/// let _ = EmbedIdsEmbeddingRequest { token_ids: &[0, 1] };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct EmbedIdsEmbeddingRequest<'a> {
    token_ids: &'a [usize],
}

impl<'a> EmbedIdsEmbeddingRequest<'a> {
    pub fn new(token_ids: &'a [usize]) -> Self { Self { token_ids } }
    pub fn token_ids(&self) -> &'a [usize] { self.token_ids }
}
