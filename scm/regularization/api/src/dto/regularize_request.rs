use mlautograd::Tensor;

/// Request DTO for [`crate::Regularizer::regularize`].
///
/// ```compile_fail,E0451
/// use regularization_api::RegularizeRegularizerRequest;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = RegularizeRegularizerRequest { input: &t };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct RegularizeRegularizerRequest<'a> {
    input: &'a Tensor,
}

impl<'a> RegularizeRegularizerRequest<'a> {
    /// Creates a new regularization request.
    pub fn new(input: &'a Tensor) -> Self {
        Self { input }
    }

    /// Returns the input tensor.
    pub fn input(&self) -> &'a Tensor {
        self.input
    }
}
