use super::super::builder::SpiStateCacherBuilder;
use super::super::spi_kv_cache_strategy::SpiKvCacheStrategy;
use state_cache_api::{KvCacheStrategy, StateCacherBuilder, StateCacherSvc};

/// Constant-memory O(1) recurrent state SPI service entrypoint.
pub struct SpiStateCacherSvc<K = ()> {
    _kv_cache_strategy: K,
    _default: SpiKvCacheStrategy,
}

impl<K> From<K> for SpiStateCacherSvc<K> {
    fn from(kv_cache_strategy: K) -> Self {
        Self {
            _kv_cache_strategy: kv_cache_strategy,
            _default: SpiKvCacheStrategy::default(),
        }
    }
}

impl Default for SpiStateCacherSvc<()> {
    fn default() -> Self {
        Self {
            _kv_cache_strategy: (),
            _default: SpiKvCacheStrategy::default(),
        }
    }
}

impl<K> StateCacherSvc for SpiStateCacherSvc<K> {
    fn builder<T: KvCacheStrategy>(
        kv_cache_strategy: T,
    ) -> impl StateCacherBuilder<KvCacheStrategy = T> {
        SpiStateCacherBuilder::from(kv_cache_strategy)
    }
}
