use crate::{Norm, NormalizerBuilder};

/// Domain service factory contract for `NormalizerSvc`.
pub trait NormalizerSvc {
    /// Returns a type-state builder initialized with the given norm layer.
    fn builder<N: Norm>(norm: N) -> impl NormalizerBuilder<Norm = N>;
}
