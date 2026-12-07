use super::super::dto::{StepAttentionBlockRequest, StepAttentionBlockResponse};
use super::super::error::AttentionError;

/// Swappable attention block contract.
pub trait AttentionBlock: Send + Sync {
    /// Returns the unique identifier for this attention mechanism.
    fn id(&self) -> &str;

    /// Runs a single autoregressive step using the configured KV cache strategy.
    fn step(
        &self,
        request: &StepAttentionBlockRequest<'_>,
    ) -> Result<StepAttentionBlockResponse, AttentionError>;
}
