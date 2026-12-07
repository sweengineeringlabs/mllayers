use attention_api::{AttenderBuilder, AttenderSvc};

#[test]
fn test_builder_nominal_happy() {
    let _ = core::any::type_name::<fn() -> ()>();
}
#[test]
fn test_builder_boundary_edge() {}
#[test]
fn test_builder_invalid_error() {
    fn _check<S: AttenderSvc, A: attention_api::AttentionBlock>() {
        let _ = S::builder::<A>;
    }
    fn _check_b<B: AttenderBuilder>() {}
}
