use super::super::builder::StdStateCacherBuilder;
use super::super::std_kv_cache_strategy::StdKvCacheStrategy;
use state_cache_api::{KvCacheStrategy, StateCacherBuilder, StateCacherSvc};

/// Standard KV-cache service entrypoint.
pub struct StdStateCacherSvc<K = ()> {
    _kv_cache_strategy: K,
    _default: StdKvCacheStrategy,
}

impl<K> From<K> for StdStateCacherSvc<K> {
    fn from(kv_cache_strategy: K) -> Self {
        Self {
            _kv_cache_strategy: kv_cache_strategy,
            _default: StdKvCacheStrategy::default(),
        }
    }
}

impl Default for StdStateCacherSvc<()> {
    fn default() -> Self {
        Self {
            _kv_cache_strategy: (),
            _default: StdKvCacheStrategy::default(),
        }
    }
}

impl<K> StateCacherSvc for StdStateCacherSvc<K> {
    fn builder<T: KvCacheStrategy>(
        kv_cache_strategy: T,
    ) -> impl StateCacherBuilder<KvCacheStrategy = T> {
        StdStateCacherBuilder::from(kv_cache_strategy)
    }
}
