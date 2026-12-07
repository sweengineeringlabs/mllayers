/// Response DTO for [`crate::state_cache::KvCacheStrategy::push`].
///
/// ```compile_fail,E0451
/// use mllayer_api::state_cache::PushKvCacheStrategyResponse;
/// let _ = PushKvCacheStrategyResponse { pushed: true };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct PushKvCacheStrategyResponse {
    pushed: bool,
}

impl PushKvCacheStrategyResponse {
    /// Creates a new KV cache push response.
    pub fn new(pushed: bool) -> Self {
        Self { pushed }
    }

    /// Returns `true` if the entry was pushed into the cache.
    pub fn pushed(&self) -> bool {
        self.pushed
    }
}
