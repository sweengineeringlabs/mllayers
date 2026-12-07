use embedding_api::{EmbedderBuilder, EmbedderSvc};

#[test]
fn test_builder_nominal_happy() {
    let _ = core::any::type_name::<fn() -> ()>();
}
#[test]
fn test_builder_boundary_edge() {}
#[test]
fn test_builder_invalid_error() {
    fn _check<S: EmbedderSvc, E: embedding_api::Embedding>() {
        let _ = S::builder::<E>;
    }
    fn _check_b<B: EmbedderBuilder>() {}
}
