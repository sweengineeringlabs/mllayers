use mlautograd::Tensor;

/// Response DTO for [`crate::state_cache::KvCacheStrategy::attend`].
///
/// ```compile_fail,E0451
/// use mllayer_api::state_cache::AttendKvCacheStrategyResponse;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = AttendKvCacheStrategyResponse { output: t };
/// ```
#[derive(Debug)]
pub struct AttendKvCacheStrategyResponse {
    output: Tensor,
}

impl AttendKvCacheStrategyResponse {
    /// Creates a new attention response.
    pub fn new(output: Tensor) -> Self {
        Self { output }
    }

    /// Returns a reference to the attended output tensor.
    pub fn output(&self) -> &Tensor {
        &self.output
    }
}
