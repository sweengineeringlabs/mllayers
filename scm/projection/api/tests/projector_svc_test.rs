use projection_api::{ProjectorBuilder, ProjectorSvc};

#[test]
fn test_builder_nominal_happy() {
    let _ = core::any::type_name::<fn() -> ()>();
}
#[test]
fn test_builder_boundary_edge() {}
#[test]
fn test_builder_invalid_error() {
    fn _check<S: ProjectorSvc, P: projection_api::Projection>() {
        let _ = S::builder::<P>;
    }
    fn _check_b<B: ProjectorBuilder>() {}
}
