use crate::{KvCacheStrategy, StateCacherBuilder};

/// Domain service factory contract for `StateCacherSvc`.
pub trait StateCacherSvc {
    /// Returns a type-state builder initialized with the given KV cache strategy.
    fn builder<K: KvCacheStrategy>(
        kv_cache_strategy: K,
    ) -> impl StateCacherBuilder<KvCacheStrategy = K>;
}
