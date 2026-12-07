use crate::{FfnBlock, FeedForwarderBuilder};

/// Domain service factory contract for `FeedForwarderSvc`.
pub trait FeedForwarderSvc {
    /// Returns a type-state builder initialized with the given FfnBlock layer.
    fn builder<N: FfnBlock>(ffn_block: N) -> impl FeedForwarderBuilder<FfnBlock = N>;
}
