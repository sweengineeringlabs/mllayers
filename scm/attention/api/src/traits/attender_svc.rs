use crate::{AttentionBlock, AttenderBuilder};

/// Domain service factory contract for `AttenderSvc`.
pub trait AttenderSvc {
    fn builder<A: AttentionBlock>(attention_block: A) -> impl AttenderBuilder<AttentionBlock = A>;
}
