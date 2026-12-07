use super::super::builder::StdStateCacherBuilder;
use super::super::std_kv_cache_strategy::StdKvCacheStrategy;
use state_cache_api::{
    AttendKvCacheStrategyRequest, AttendKvCacheStrategyResponse, KvCacheStrategy,
    PushKvCacheStrategyRequest, PushKvCacheStrategyResponse, StateCacheError, StateCacherBuilder,
    StateCacherSvc,
};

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

impl KvCacheStrategy for StdStateCacherSvc<()> {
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
