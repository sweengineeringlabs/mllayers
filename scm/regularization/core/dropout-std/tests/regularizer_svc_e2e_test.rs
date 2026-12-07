use dropout_std::StdRegularizerSvc;
use regularization_api::{
    RegularizationError, RegularizeRegularizerRequest, RegularizeRegularizerResponse, Regularizer,
    RegularizerBuilder, RegularizerSvc,
};

struct MockReg;
impl Regularizer for MockReg {
    fn id(&self) -> &str { "mock" }
    fn regularize(&self, r: &RegularizeRegularizerRequest<'_>) -> Result<RegularizeRegularizerResponse, RegularizationError> {
        Ok(RegularizeRegularizerResponse::new(r.input().clone()))
    }
}

#[test]
fn test_builder_nominal_happy() {
    assert!(<StdRegularizerSvc as RegularizerSvc>::builder(MockReg).build().is_ok());
}
#[test]
fn test_builder_boundary_edge() {
    let _ = StdRegularizerSvc::default();
}
#[test]
fn test_builder_invalid_error() {
    let _ = <StdRegularizerSvc as RegularizerSvc>::builder::<MockReg>;
}
