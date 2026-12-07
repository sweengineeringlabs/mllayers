use crate::{NormalizationError, NormalizeNormRequest, NormalizeNormResponse};
use mlautograd::Tensor;

/// Swappable normalization contract (`LayerNorm`, `BatchNorm1d`, `RMSNorm`).
pub trait Norm: Send + Sync {
    /// Returns the unique identifier for this normalization strategy.
    fn id(&self) -> &str;

    /// Normalizes an input tensor.
    fn normalize(
        &self,
        request: &NormalizeNormRequest<'_>,
    ) -> Result<NormalizeNormResponse, NormalizationError>;

    /// Returns immutable references to trainable parameter tensors.
    fn parameters(&self) -> Vec<&Tensor>;
}
