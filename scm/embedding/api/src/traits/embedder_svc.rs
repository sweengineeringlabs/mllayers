use crate::{EmbedderBuilder, Embedding};

/// Domain service factory contract for `EmbedderSvc`.
pub trait EmbedderSvc {
    fn builder<E: Embedding>(embedding: E) -> impl EmbedderBuilder<Embedding = E>;
}
