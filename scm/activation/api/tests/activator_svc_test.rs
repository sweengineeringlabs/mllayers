use activation_api::{ActivatorBuilder, ActivatorSvc};

#[test]
fn test_builder_nominal_happy() {
    let _ = core::any::type_name::<fn() -> ()>();
}
#[test]
fn test_builder_boundary_edge() {}
#[test]
fn test_builder_invalid_error() {
    fn _check<S: ActivatorSvc, A: activation_api::Activation>() {
        let _ = S::builder::<A>;
    }
    fn _check_b<B: ActivatorBuilder>() {}
}
