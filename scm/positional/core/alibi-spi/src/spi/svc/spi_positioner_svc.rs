use super::super::builder::SpiPositionerBuilder;
use super::super::spi_positional_encoding::SpiPositionalEncoding;
use positional_api::{PositionalEncoding, PositionerBuilder, PositionerSvc};

/// ALiBi positional encoding SPI service entrypoint.
pub struct SpiPositionerSvc<A = ()> {
    _positional_encoding: A,
    _default: SpiPositionalEncoding,
}

impl<A> From<A> for SpiPositionerSvc<A> {
    fn from(positional_encoding: A) -> Self {
        Self {
            _positional_encoding: positional_encoding,
            _default: SpiPositionalEncoding,
        }
    }
}

impl Default for SpiPositionerSvc<()> {
    fn default() -> Self {
        Self {
            _positional_encoding: (),
            _default: SpiPositionalEncoding,
        }
    }
}

impl<A> PositionerSvc for SpiPositionerSvc<A> {
    fn builder<T: PositionalEncoding>(
        positional_encoding: T,
    ) -> impl PositionerBuilder<PositionalEncoding = T> {
        SpiPositionerBuilder::from(positional_encoding)
    }
}
