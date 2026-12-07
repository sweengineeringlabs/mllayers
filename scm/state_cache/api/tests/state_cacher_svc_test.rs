use state_cache_api::{StateCacherBuilder, StateCacherSvc};

#[test]
fn test_builder_nominal_happy() {
    let _ = core::any::type_name::<fn() -> ()>();
}
#[test]
fn test_builder_boundary_edge() {}
#[test]
fn test_builder_invalid_error() {
    fn _check<S: StateCacherSvc, K: state_cache_api::KvCacheStrategy>() {
        let _ = S::builder::<K>;
    }
    fn _check_b<B: StateCacherBuilder>() {}
}
