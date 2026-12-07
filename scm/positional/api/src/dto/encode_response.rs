use mlautograd::Tensor;

/// Response DTO for [`crate::positional_encoding::encode`].
///
/// ```compile_fail,E0451
/// use positional_api::EncodePositionalEncodingResponse;
/// use mlautograd::Tensor;
/// let t = Tensor::zeros(&[1, 1]);
/// let _ = EncodePositionalEncodingResponse { output: t };
/// ```
#[derive(Debug)]
pub struct EncodePositionalEncodingResponse {
    output: Tensor,
}

impl EncodePositionalEncodingResponse {
    /// Creates a new PositionalEncoding response.
    pub fn new(output: Tensor) -> Self {
        Self { output }
    }

    /// Returns a reference to the output tensor.
    pub fn output(&self) -> &Tensor {
        &self.output
    }
}
