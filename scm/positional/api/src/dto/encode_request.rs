use mlautograd::Tensor;

/// Request DTO for [`crate::positional_encoding::encode`].
///
/// ```compile_fail,E0451
/// use positional_api::EncodePositionalEncodingRequest;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = EncodePositionalEncodingRequest { input: &t };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct EncodePositionalEncodingRequest<'a> {
    input: &'a Tensor,
}

impl<'a> EncodePositionalEncodingRequest<'a> {
    /// Creates a new PositionalEncoding request.
    pub fn new(input: &'a Tensor) -> Self {
        Self { input }
    }

    /// Returns the input tensor.
    pub fn input(&self) -> &'a Tensor {
        self.input
    }
}
