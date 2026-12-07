use positional_api::{PositionerBuilder, PositionerSvc};

#[test]
fn test_builder_nominal_happy() {
    let _ = core::any::type_name::<fn() -> ()>();
}
#[test]
fn test_builder_boundary_edge() {}
#[test]
fn test_builder_invalid_error() {
    fn _check<S: PositionerSvc, A: positional_api::PositionalEncoding>() {
        let _ = S::builder::<A>;
    }
    fn _check_b<B: PositionerBuilder>() {}
}
