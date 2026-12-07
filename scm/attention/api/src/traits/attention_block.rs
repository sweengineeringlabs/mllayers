use crate::{AttentionError, StepAttentionBlockRequest, StepAttentionBlockResponse};

/// Swappable attention block contract (`FullGqaAttention`, `GatedDeltaNet`).
pub trait AttentionBlock: Send + Sync {
    fn id(&self) -> &str;
    fn step(
        &self,
        request: &StepAttentionBlockRequest<'_>,
    ) -> Result<StepAttentionBlockResponse, AttentionError>;
}
