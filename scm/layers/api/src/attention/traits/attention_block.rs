use crate::state_cache::KvCacheStrategy;
use crate::Layer;
use mlautograd::{MlResult, Tensor};

/// Swappable attention / sequence-mixer layer (`FullGqaAttention`, `GatedDeltaNet`).
pub trait AttentionBlock: Layer + Send + Sync {
    fn id(&self) -> &str;
    fn step(&mut self, input: &Tensor, cache: &mut dyn KvCacheStrategy) -> MlResult<Tensor>;
}
