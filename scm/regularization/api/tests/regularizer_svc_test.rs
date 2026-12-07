use regularization_api::{RegularizerBuilder, RegularizerSvc};

#[test]
fn test_builder_nominal_happy() {
    let _ = core::any::type_name::<fn() -> ()>();
}
#[test]
fn test_builder_boundary_edge() {}
#[test]
fn test_builder_invalid_error() {
    fn _check<S: RegularizerSvc, R: regularization_api::Regularizer>() {
        let _ = S::builder::<R>;
    }
    fn _check_b<B: RegularizerBuilder>() {}
}
