use crate::LayerBuilder;

/// Domain service factory contract for `LayerSvc`.
pub trait LayerSvc {
    fn builder() -> impl LayerBuilder;
}
