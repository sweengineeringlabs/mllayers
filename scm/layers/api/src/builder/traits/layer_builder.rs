use super::super::error::BuilderError;
use crate::Layer;

/// Type-state builder contract for constructing a [`Layer`].
///
/// ```compile_fail,E0277
/// use mllayer_api::LayerBuilder;
/// struct NotAnImpl;
/// fn f<B: LayerBuilder>(b: B) { let _ = b.with_layer(NotAnImpl); }
/// ```
pub trait LayerBuilder: Sized {
    type Layer: Layer;
    type WithLayer<T: Layer>: LayerBuilder<Layer = T>;

    fn with_layer<T: Layer>(self, layer: T) -> Self::WithLayer<T>;
    fn build(self) -> Result<impl Layer, BuilderError>;
}
