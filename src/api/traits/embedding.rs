use mlautograd::{MlResult, Tensor};
use super::layer::Layer;

/// Swappable token embedding & LM-head projection layer.
pub trait Embedding: Layer + Send + Sync {
    fn id(&self) -> &str;
    fn vocab_size(&self) -> usize;
    fn d_model(&self) -> usize;
    fn weight_bytes(&self) -> usize;
    fn embed_ids(&self, token_ids: &[usize]) -> MlResult<Tensor>;
    fn project_logits(&self, hidden: &Tensor) -> MlResult<Tensor>;
}
