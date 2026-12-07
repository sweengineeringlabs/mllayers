use mllayer_api::{BuilderError, Layer, LayerBuilder};

/// Type-state builder implementing [`LayerBuilder`] for [`Layer`].
pub(crate) struct StdLayerBuilder<L> {
    layer: L,
}

impl<L: Layer> From<L> for StdLayerBuilder<L> {
    fn from(layer: L) -> Self {
        Self { layer }
    }
}

impl<L: Layer> LayerBuilder for StdLayerBuilder<L> {
    type Layer = L;
    type WithLayer<T: Layer> = StdLayerBuilder<T>;

    fn with_layer<T: Layer>(self, layer: T) -> Self::WithLayer<T> {
        StdLayerBuilder { layer }
    }

    fn build(self) -> Result<impl Layer, BuilderError> {
        Ok(self.layer)
    }
}
