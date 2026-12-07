use mlautograd::Tensor;

/// Request DTO for [`crate::Norm::normalize`].
///
/// ```compile_fail,E0451
/// use normalization_api::NormalizeNormRequest;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = NormalizeNormRequest { input: &t };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct NormalizeNormRequest<'a> {
    input: &'a Tensor,
}

impl<'a> NormalizeNormRequest<'a> {
    /// Creates a new normalization request.
    pub fn new(input: &'a Tensor) -> Self {
        Self { input }
    }

    /// Returns the input tensor.
    pub fn input(&self) -> &'a Tensor {
        self.input
    }
}
