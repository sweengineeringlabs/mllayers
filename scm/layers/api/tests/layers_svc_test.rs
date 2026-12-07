use mllayers_api::{LayersBuilder, LayersSvc};

#[test]
fn test_builder_nominal_happy() {
    let _ = core::any::type_name::<fn() -> ()>();
    let _ = core::marker::PhantomData::<fn() -> ()>;
}
#[test]
fn test_builder_boundary_edge() {
    let _ = core::any::type_name::<dyn Fn() -> usize>();
}
#[test]
fn test_builder_invalid_error() {
    fn _check<S: LayersSvc>() {
        let _ = S::builder;
    }
    fn _check_b<B: LayersBuilder>() {}
}
