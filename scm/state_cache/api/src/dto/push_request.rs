use mlautograd::Tensor;

/// Request DTO for [`crate::KvCacheStrategy::push`].
///
/// ```compile_fail,E0451
/// use state_cache_api::PushKvCacheStrategyRequest;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = PushKvCacheStrategyRequest { key: &t, val: &t };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct PushKvCacheStrategyRequest<'a> {
    key: &'a Tensor,
    val: &'a Tensor,
}

impl<'a> PushKvCacheStrategyRequest<'a> {
    /// Creates a new KV cache push request.
    pub fn new(key: &'a Tensor, val: &'a Tensor) -> Self {
        Self { key, val }
    }

    /// Returns the key tensor.
    pub fn key(&self) -> &'a Tensor {
        self.key
    }

    /// Returns the value tensor.
    pub fn val(&self) -> &'a Tensor {
        self.val
    }
}
