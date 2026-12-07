use crate::{BuilderError, KvCacheStrategy, StateCacherSvc};

/// Type-state builder contract for constructing a [`StateCacherSvc`].
///
/// ```compile_fail,E0277
/// use state_cache_api::StateCacherBuilder;
/// struct NotAnImpl;
/// fn f<B: StateCacherBuilder>(b: B) { let _ = b.with_kv_cache_strategy(NotAnImpl); }
/// ```
pub trait StateCacherBuilder: Sized {
    type KvCacheStrategy: KvCacheStrategy;
    type WithKvCacheStrategy<T: KvCacheStrategy>: StateCacherBuilder<KvCacheStrategy = T>;

    fn with_kv_cache_strategy<T: KvCacheStrategy>(
        self,
        kv_cache_strategy: T,
    ) -> Self::WithKvCacheStrategy<T>;
    fn build(self) -> Result<impl StateCacherSvc, BuilderError>;
}
