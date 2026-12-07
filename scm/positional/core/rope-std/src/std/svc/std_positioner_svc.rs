use super::super::builder::StdPositionerBuilder;
use super::super::std_positional_encoding::StdPositionalEncoding;
use positional_api::{PositionalEncoding, PositionerBuilder, PositionerSvc};

/// Standard RoPE positional encoding service entrypoint.
pub struct StdPositionerSvc<A = ()> {
    _positional_encoding: A,
    _default: StdPositionalEncoding,
}

impl<A> From<A> for StdPositionerSvc<A> {
    fn from(positional_encoding: A) -> Self {
        Self {
            _positional_encoding: positional_encoding,
            _default: StdPositionalEncoding,
        }
    }
}

impl Default for StdPositionerSvc<()> {
    fn default() -> Self {
        Self {
            _positional_encoding: (),
            _default: StdPositionalEncoding,
        }
    }
}

impl<A> PositionerSvc for StdPositionerSvc<A> {
    fn builder<T: PositionalEncoding>(
        positional_encoding: T,
    ) -> impl PositionerBuilder<PositionalEncoding = T> {
        StdPositionerBuilder::from(positional_encoding)
    }
}
