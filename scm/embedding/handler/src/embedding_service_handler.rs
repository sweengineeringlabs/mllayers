use embedding_api::{
    EmbedderBuilder, EmbedderSvc, Embedding, EmbeddingError, EmbedIdsEmbeddingRequest, EmbedIdsEmbeddingResponse,
};
use token_embedding_std::StdEmbedderSvc;

/// Stateless dispatch handler routing $(System.Collections.Hashtable.tr) operations to [$(System.Collections.Hashtable.svc)].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EmbeddingServiceHandler;

impl EmbeddingServiceHandler {
    /// Dispatches $(System.Collections.Hashtable.fn) through [$(System.Collections.Hashtable.svc)].
    pub fn embed_ids<P: Embedding>(
        provider: P,
        req: &EmbedIdsEmbeddingRequest<'_>,
    ) -> Result<EmbedIdsEmbeddingResponse, EmbeddingError> {
        let svc = StdEmbedderSvc::<()>::builder(provider).build()?;
        svc.embed_ids(req)
    }
}
