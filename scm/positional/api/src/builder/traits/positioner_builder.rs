use super::super::error::BuilderError;
use crate::PositionalEncoding;

/// Type-state builder contract for constructing an [`PositionalEncoding`].
///
/// ```compile_fail,E0277
/// use positional_api::PositionerBuilder;
/// struct NotAnImpl;
/// fn f<B: PositionerBuilder>(b: B) { let _ = b.with_positional_encoding(NotAnImpl); }
/// ```
pub trait PositionerBuilder: Sized {
    type PositionalEncoding: PositionalEncoding;
    type WithPositionalEncoding<T: PositionalEncoding>: PositionerBuilder<PositionalEncoding = T>;

    fn with_positional_encoding<T: PositionalEncoding>(self, positional_encoding: T) -> Self::WithPositionalEncoding<T>;
    fn build(self) -> Result<impl PositionalEncoding, BuilderError>;
}
