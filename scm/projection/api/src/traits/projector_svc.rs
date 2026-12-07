use crate::{Projection, ProjectorBuilder};

/// Domain service factory contract for `ProjectorSvc`.
pub trait ProjectorSvc {
    /// Returns a type-state builder initialized with the given projection.
    fn builder<P: Projection>(projection: P) -> impl ProjectorBuilder<Projection = P>;
}
