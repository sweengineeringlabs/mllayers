use mlautograd::{MlResult, Tensor};
use super::kv_cache_strategy::KvCacheStrategy;
use super::layer::Layer;

/// Swappable attention / sequence-mixer layer (`FullGqaAttention`, `GatedDeltaNet`).
pub trait AttentionBlock: Layer + Send + Sync {
    fn id(&self) -> &str;
    fn step(&mut self, input: &Tensor, cache: &mut dyn KvCacheStrategy) -> MlResult<Tensor>;
}
