use crate::{Activation, ActivatorBuilder};

/// Domain service factory contract for `ActivatorSvc`.
pub trait ActivatorSvc {
    /// Returns a type-state builder initialized with the given activation.
    fn builder<A: Activation>(activation: A) -> impl ActivatorBuilder<Activation = A>;
}
