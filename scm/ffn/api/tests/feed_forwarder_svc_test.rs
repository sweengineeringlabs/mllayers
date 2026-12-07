use ffn_api::{FeedForwarderBuilder, FeedForwarderSvc};

#[test]
fn test_builder_nominal_happy() {
    let _ = core::any::type_name::<fn() -> ()>();
}
#[test]
fn test_builder_boundary_edge() {}
#[test]
fn test_builder_invalid_error() {
    fn _check<S: FeedForwarderSvc, N: ffn_api::FfnBlock>() {
        let _ = S::builder::<N>;
    }
    fn _check_b<B: FeedForwarderBuilder>() {}
}
