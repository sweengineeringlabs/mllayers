use crate::{Layer, LayerBuilder};

/// Domain service factory contract for `LayerSvc`.
pub trait LayerSvc {
    /// Returns a type-state builder initialized with the given layer.
    fn builder<L: Layer>(layer: L) -> impl LayerBuilder<Layer = L>;
}
