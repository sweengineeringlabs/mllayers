use super::super::svc::StdLayerSvc;
use mllayer_api::{BuilderError, Layer, LayerBuilder, LayerError};

/// Type-state builder implementing [`LayerBuilder`] for [`StdLayerSvc`].
pub(crate) struct StdLayerBuilder<L> {
    layer: Option<L>,
}

impl<L: Layer> From<L> for StdLayerBuilder<L> {
    fn from(layer: L) -> Self {
        Self { layer: Some(layer) }
    }
}

impl<L: Layer> LayerBuilder for StdLayerBuilder<L> {
    type Layer = L;
    type WithLayer<T: Layer> = StdLayerBuilder<T>;

    fn with_layer<T: Layer>(self, layer: T) -> Self::WithLayer<T> {
        StdLayerBuilder { layer: Some(layer) }
    }

    fn build(self) -> Result<impl mllayer_api::LayerSvc, BuilderError> {
        let Some(layer) = self.layer else {
            return Err(LayerError::InvalidConfig("missing layer".to_owned()));
        };
        Ok(StdLayerSvc::from(layer))
    }
}
