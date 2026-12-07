use super::super::svc::SpiStateCacherSvc;
use state_cache_api::{BuilderError, KvCacheStrategy, StateCacherBuilder, StateCacherSvc};

pub(crate) struct SpiStateCacherBuilder<K> {
    kv_cache_strategy: K,
}

impl<K: KvCacheStrategy> From<K> for SpiStateCacherBuilder<K> {
    fn from(kv_cache_strategy: K) -> Self {
        Self { kv_cache_strategy }
    }
}

impl<K: KvCacheStrategy> StateCacherBuilder for SpiStateCacherBuilder<K> {
    type KvCacheStrategy = K;
    type WithKvCacheStrategy<T: KvCacheStrategy> = SpiStateCacherBuilder<T>;

    fn with_kv_cache_strategy<T: KvCacheStrategy>(
        self,
        kv_cache_strategy: T,
    ) -> Self::WithKvCacheStrategy<T> {
        SpiStateCacherBuilder { kv_cache_strategy }
    }

    fn build(self) -> Result<impl StateCacherSvc, BuilderError> {
        Ok(SpiStateCacherSvc::from(self.kv_cache_strategy))
    }
}
