use super::super::builder::SpiStateCacherBuilder;
use super::super::spi_kv_cache_strategy::SpiKvCacheStrategy;
use state_cache_api::{
    AttendKvCacheStrategyRequest, AttendKvCacheStrategyResponse, KvCacheStrategy,
    PushKvCacheStrategyRequest, PushKvCacheStrategyResponse, StateCacheError, StateCacherBuilder,
    StateCacherSvc,
};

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

impl KvCacheStrategy for SpiStateCacherSvc<()> {
    fn id(&self) -> &str {
        self._default.id()
    }

    fn is_constant_memory(&self) -> bool {
        self._default.is_constant_memory()
    }

    fn state_bytes(&self) -> usize {
        self._default.state_bytes()
    }

    fn push(
        &self,
        request: &PushKvCacheStrategyRequest<'_>,
    ) -> Result<PushKvCacheStrategyResponse, StateCacheError> {
        self._default.push(request)
    }

    fn attend(
        &self,
        request: &AttendKvCacheStrategyRequest<'_>,
    ) -> Result<AttendKvCacheStrategyResponse, StateCacheError> {
        self._default.attend(request)
    }

    fn clear(&self) {
        self._default.clear();
    }
}
