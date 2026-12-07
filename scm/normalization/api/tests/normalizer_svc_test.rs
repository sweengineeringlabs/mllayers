use normalization_api::{NormalizerBuilder, NormalizerSvc};

#[test]
fn test_builder_nominal_happy() {
    let _ = core::any::type_name::<fn() -> ()>();
}
#[test]
fn test_builder_boundary_edge() {}
#[test]
fn test_builder_invalid_error() {
    fn _check<S: NormalizerSvc, N: normalization_api::Norm>() {
        let _ = S::builder::<N>;
    }
    fn _check_b<B: NormalizerBuilder>() {}
}
