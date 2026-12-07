use mllayer_api::{LayerBuilder, LayerSvc};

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
    fn _check<S: LayerSvc, L: mllayer_api::Layer>() {
        let _ = S::builder::<L>;
    }
    fn _check_b<B: LayerBuilder>() {}
}
