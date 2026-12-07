use crate::{Layer, LayerBuilder};

/// Domain service factory contract for `LayerSvc`.
pub trait LayerSvc {
    fn builder<L: Layer>(layer: L) -> impl LayerBuilder<Layer = L>;
}
