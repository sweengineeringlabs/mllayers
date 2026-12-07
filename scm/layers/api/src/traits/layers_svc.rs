use crate::LayersBuilder;

/// Domain service factory contract for `LayersSvc`.
pub trait LayersSvc {
    fn builder() -> impl LayersBuilder;
}
