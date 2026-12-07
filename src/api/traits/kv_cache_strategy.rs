use mlautograd::{MlResult, Tensor};

/// Swappable KV-cache or fixed-state memory strategy (`StandardKvCache`, `RecurrentFixedState`).
pub trait KvCacheStrategy: Send + Sync {
    fn id(&self) -> &str;
    fn is_constant_memory(&self) -> bool;
    fn state_bytes(&self) -> usize;
    fn push(&mut self, key: &Tensor, val: &Tensor) -> MlResult<()>;
    fn attend(&self, query: &Tensor) -> MlResult<Tensor>;
    fn clear(&mut self);
}
