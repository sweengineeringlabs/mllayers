use crate::{FfnError, ForwardFfnBlockRequest, ForwardFfnBlockResponse};
use mlautograd::Tensor;

/// Swappable FfnBlockalization contract (`LayerFfnBlock`, `BatchFfnBlock1d`, `RMSFfnBlock`).
pub trait FfnBlock: Send + Sync {
    /// Returns the unique identifier for this FfnBlockalization strategy.
    fn id(&self) -> &str;

    /// forwards an input tensor.
    fn forward(
        &self,
        request: &ForwardFfnBlockRequest<'_>,
    ) -> Result<ForwardFfnBlockResponse, FfnError>;

    /// Returns immutable references to trainable parameter tensors.
    fn parameters(&self) -> Vec<&Tensor>;
}
