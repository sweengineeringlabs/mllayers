use crate::{RegularizationError, RegularizeRegularizerRequest, RegularizeRegularizerResponse};

/// Swappable regularization contract (`Dropout`).
pub trait Regularizer: Send + Sync {
    /// Returns the unique identifier for this regularization strategy.
    fn id(&self) -> &str;

    /// Applies regularization to the input tensor.
    fn regularize(
        &self,
        request: &RegularizeRegularizerRequest<'_>,
    ) -> Result<RegularizeRegularizerResponse, RegularizationError>;
}
