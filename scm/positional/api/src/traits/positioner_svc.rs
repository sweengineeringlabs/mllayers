use crate::{PositionalEncoding, PositionerBuilder};

/// Domain service factory contract for `PositionerSvc`.
pub trait PositionerSvc {
    /// Returns a type-state builder initialized with the given PositionalEncoding.
    fn builder<A: PositionalEncoding>(positional_encoding: A) -> impl PositionerBuilder<PositionalEncoding = A>;
}
