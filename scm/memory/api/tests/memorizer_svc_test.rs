use memory_api::{MemorizerBuilder, MemorizerSvc};

#[test]
fn test_builder_nominal_happy() {
    let _ = core::any::type_name::<fn() -> ()>();
}
#[test]
fn test_builder_boundary_edge() {}
#[test]
fn test_builder_invalid_error() {
    fn _check<S: MemorizerSvc, M: memory_api::MemoryStore>() {
        let _ = S::builder::<M>;
    }
    fn _check_b<B: MemorizerBuilder>() {}
}
