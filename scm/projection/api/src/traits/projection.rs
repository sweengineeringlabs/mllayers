use crate::{ProjectProjectionRequest, ProjectProjectionResponse, ProjectionError};
use mlautograd::Tensor;

/// Swappable linear/convolutional/LoRA projection contract.
pub trait Projection: Send + Sync {
    /// Returns the unique identifier for this projection strategy.
    fn id(&self) -> &str;

    /// Projects an input tensor.
    fn project(
        &self,
        request: &ProjectProjectionRequest<'_>,
    ) -> Result<ProjectProjectionResponse, ProjectionError>;

    /// Returns immutable references to trainable parameter tensors.
    fn parameters(&self) -> Vec<&Tensor>;
}
