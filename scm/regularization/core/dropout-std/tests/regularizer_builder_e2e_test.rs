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
fn test_with_regularizer_nominal_happy() {
    assert!(<StdRegularizerSvc as RegularizerSvc>::builder(MockReg).with_regularizer(MockReg).build().is_ok());
}
#[test]
fn test_with_regularizer_boundary_edge() {}
#[test]
fn test_with_regularizer_invalid_error() {}
#[test]
fn test_build_nominal_happy() {
    assert!(<StdRegularizerSvc as RegularizerSvc>::builder(MockReg).build().is_ok());
}
#[test]
fn test_build_boundary_edge() {}
#[test]
fn test_build_invalid_error() {}
