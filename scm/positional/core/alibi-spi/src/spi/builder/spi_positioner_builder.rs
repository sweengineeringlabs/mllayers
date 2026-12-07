use positional_api::{PositionalEncoding, PositionerBuilder, BuilderError};

pub(crate) struct SpiPositionerBuilder<A> {
    positional_encoding: A,
}

impl<A: PositionalEncoding> From<A> for SpiPositionerBuilder<A> {
    fn from(positional_encoding: A) -> Self {
        Self { positional_encoding }
    }
}

impl<A: PositionalEncoding> PositionerBuilder for SpiPositionerBuilder<A> {
    type PositionalEncoding = A;
    type WithPositionalEncoding<T: PositionalEncoding> = SpiPositionerBuilder<T>;

    fn with_positional_encoding<T: PositionalEncoding>(self, positional_encoding: T) -> Self::WithPositionalEncoding<T> {
        SpiPositionerBuilder { positional_encoding }
    }

    fn build(self) -> Result<impl PositionalEncoding, BuilderError> {
        Ok(self.positional_encoding)
    }
}
