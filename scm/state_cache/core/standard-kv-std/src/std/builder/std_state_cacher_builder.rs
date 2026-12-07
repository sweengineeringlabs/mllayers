use super::super::svc::StdStateCacherSvc;
use state_cache_api::{BuilderError, KvCacheStrategy, StateCacherBuilder, StateCacherSvc};

pub(crate) struct StdStateCacherBuilder<K> {
    kv_cache_strategy: K,
}

impl<K: KvCacheStrategy> From<K> for StdStateCacherBuilder<K> {
    fn from(kv_cache_strategy: K) -> Self {
        Self { kv_cache_strategy }
    }
}

impl<K: KvCacheStrategy> StateCacherBuilder for StdStateCacherBuilder<K> {
    type KvCacheStrategy = K;
    type WithKvCacheStrategy<T: KvCacheStrategy> = StdStateCacherBuilder<T>;

    fn with_kv_cache_strategy<T: KvCacheStrategy>(
        self,
        kv_cache_strategy: T,
    ) -> Self::WithKvCacheStrategy<T> {
        StdStateCacherBuilder { kv_cache_strategy }
    }

    fn build(self) -> Result<impl StateCacherSvc, BuilderError> {
        Ok(StdStateCacherSvc::from(self.kv_cache_strategy))
    }
}
