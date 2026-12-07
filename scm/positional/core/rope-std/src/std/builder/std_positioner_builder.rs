use positional_api::{PositionalEncoding, PositionerBuilder, BuilderError};

pub(crate) struct StdPositionerBuilder<A> {
    positional_encoding: A,
}

impl<A: PositionalEncoding> From<A> for StdPositionerBuilder<A> {
    fn from(positional_encoding: A) -> Self {
        Self { positional_encoding }
    }
}

impl<A: PositionalEncoding> PositionerBuilder for StdPositionerBuilder<A> {
    type PositionalEncoding = A;
    type WithPositionalEncoding<T: PositionalEncoding> = StdPositionerBuilder<T>;

    fn with_positional_encoding<T: PositionalEncoding>(self, positional_encoding: T) -> Self::WithPositionalEncoding<T> {
        StdPositionerBuilder { positional_encoding }
    }

    fn build(self) -> Result<impl PositionalEncoding, BuilderError> {
        Ok(self.positional_encoding)
    }
}
