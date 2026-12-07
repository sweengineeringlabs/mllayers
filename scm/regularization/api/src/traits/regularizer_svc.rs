use crate::{Regularizer, RegularizerBuilder};

/// Domain service factory contract for `RegularizerSvc`.
pub trait RegularizerSvc {
    /// Returns a type-state builder initialized with the given regularizer.
    fn builder<R: Regularizer>(regularizer: R) -> impl RegularizerBuilder<Regularizer = R>;
}
