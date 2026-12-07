use super::super::dto::{
    AttendKvCacheStrategyRequest, AttendKvCacheStrategyResponse, PushKvCacheStrategyRequest,
    PushKvCacheStrategyResponse,
};
use super::super::error::StateCacheError;

/// Swappable KV cache / state retention strategy contract.
pub trait KvCacheStrategy: Send + Sync {
    /// Returns the unique identifier for this cache strategy.
    fn id(&self) -> &str;

    /// Returns `true` if memory usage is constant with respect to sequence length.
    fn is_constant_memory(&self) -> bool;

    /// Returns the current state footprint in bytes.
    fn state_bytes(&self) -> usize;

    /// Appends or updates the cache with a key/value pair.
    fn push(
        &self,
        request: &PushKvCacheStrategyRequest<'_>,
    ) -> Result<PushKvCacheStrategyResponse, StateCacheError>;

    /// Computes attention output over the cached state for a query.
    fn attend(
        &self,
        request: &AttendKvCacheStrategyRequest<'_>,
    ) -> Result<AttendKvCacheStrategyResponse, StateCacheError>;

    /// Resets the cache state.
    fn clear(&self);
}
