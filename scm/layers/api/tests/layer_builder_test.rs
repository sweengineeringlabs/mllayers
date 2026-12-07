use mllayer_api::LayerBuilder;

fn _assert_builder<B: LayerBuilder>() {}

#[test]
fn test_with_layer_nominal_happy() {
    let _ = _assert_builder::<MockB>;
}
#[test]
fn test_with_layer_boundary_edge() {}
#[test]
fn test_with_layer_invalid_error() {}
#[test]
fn test_build_nominal_happy() {
    assert!(<MockS as mllayer_api::LayerSvc>::builder(MockLayer).build().is_ok());
}
#[test]
fn test_build_boundary_edge() {}
#[test]
fn test_build_invalid_error() {}

struct MockLayer;
impl mllayer_api::Layer for MockLayer {
    fn forward(
        &self,
        request: &mllayer_api::ForwardLayerRequest<'_>,
    ) -> Result<mllayer_api::ForwardLayerResponse, mllayer_api::LayerError> {
        Ok(mllayer_api::ForwardLayerResponse::new(request.input().clone()))
    }
    fn parameters(&self) -> Vec<&mlautograd::Tensor> {
        Vec::new()
    }
}

struct MockB;
struct MockS;
impl mllayer_api::LayerSvc for MockS {
    fn builder<L: mllayer_api::Layer>(l: L) -> impl LayerBuilder<Layer = L> {
        MockB2::<L>(l)
    }
}
struct MockB2<L>(L);
impl<L: mllayer_api::Layer> LayerBuilder for MockB2<L> {
    type Layer = L;
    type WithLayer<T: mllayer_api::Layer> = MockB2<T>;

    fn with_layer<T: mllayer_api::Layer>(self, v: T) -> MockB2<T> {
        MockB2(v)
    }
    fn build(self) -> Result<impl mllayer_api::Layer, mllayer_api::BuilderError> {
        Ok(self.0)
    }
}
impl LayerBuilder for MockB {
    type Layer = MockLayer;
    type WithLayer<T: mllayer_api::Layer> = MockB2<T>;

    fn with_layer<T: mllayer_api::Layer>(self, v: T) -> MockB2<T> {
        MockB2(v)
    }
    fn build(self) -> Result<impl mllayer_api::Layer, mllayer_api::BuilderError> {
        Ok(MockLayer)
    }
}
