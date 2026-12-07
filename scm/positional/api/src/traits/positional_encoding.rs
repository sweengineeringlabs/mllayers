use crate::{EncodePositionalEncodingRequest, EncodePositionalEncodingResponse, PositionalError};

/// Swappable PositionalEncoding contract (`SiLU`, `GELU`, `ReLU`, `Sigmoid`, `Tanh`).
pub trait PositionalEncoding: Send + Sync {
    /// Returns the unique identifier for this PositionalEncoding function.
    fn id(&self) -> &str;

    /// Applies the PositionalEncoding function to the input tensor.
    fn encode(
        &self,
        request: &EncodePositionalEncodingRequest<'_>,
    ) -> Result<EncodePositionalEncodingResponse, PositionalError>;
}
