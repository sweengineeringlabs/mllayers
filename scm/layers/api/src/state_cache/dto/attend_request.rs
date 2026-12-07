use mlautograd::Tensor;

/// Request DTO for [`crate::state_cache::KvCacheStrategy::attend`].
///
/// ```compile_fail,E0451
/// use mllayer_api::state_cache::AttendKvCacheStrategyRequest;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = AttendKvCacheStrategyRequest { query: &t };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct AttendKvCacheStrategyRequest<'a> {
    query: &'a Tensor,
}

impl<'a> AttendKvCacheStrategyRequest<'a> {
    /// Creates a new attention query request.
    pub fn new(query: &'a Tensor) -> Self {
        Self { query }
    }

    /// Returns the query tensor.
    pub fn query(&self) -> &'a Tensor {
        self.query
    }
}
