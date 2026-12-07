use super::super::builder::StdLayerBuilder;
use super::super::std_layer::StdLayer;
use mlautograd::Tensor;
use mllayer_api::{
    ForwardLayerRequest, ForwardLayerResponse, Layer, LayerBuilder, LayerError, LayerSvc,
};

/// Composed pure-Rust layer pipeline assembled via [`StdLayerBuilder`].
pub struct StdLayerSvc<L = ()> {
    _layer: L,
    _default: StdLayer,
}

impl Default for StdLayerSvc<()> {
    fn default() -> Self {
        Self {
            _layer: (),
            _default: StdLayer,
        }
    }
}

impl<L> LayerSvc for StdLayerSvc<L> {
    fn builder<T: Layer>(layer: T) -> impl LayerBuilder<Layer = T> {
        StdLayerBuilder::from(layer)
    }
}

impl<L> From<L> for StdLayerSvc<L> {
    fn from(layer: L) -> Self {
        Self {
            _layer: layer,
            _default: StdLayer,
        }
    }
}

impl Layer for StdLayerSvc<()> {
    fn forward(&self, request: &ForwardLayerRequest<'_>) -> Result<ForwardLayerResponse, LayerError> {
        self._default.forward(request)
    }

    fn parameters(&self) -> Vec<&Tensor> {
        self._default.parameters()
    }
}
