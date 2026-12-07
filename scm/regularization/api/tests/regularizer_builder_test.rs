use regularization_api::{
    BuilderError, RegularizationError, RegularizeRegularizerRequest,
    RegularizeRegularizerResponse, Regularizer, RegularizerBuilder, RegularizerSvc,
};

struct MockReg;
impl Regularizer for MockReg {
    fn id(&self) -> &str { "mock" }
    fn regularize(&self, r: &RegularizeRegularizerRequest<'_>) -> Result<RegularizeRegularizerResponse, RegularizationError> {
        Ok(RegularizeRegularizerResponse::new(r.input().clone()))
    }
}
struct MockS;
impl RegularizerSvc for MockS {
    fn builder<R: Regularizer>(r: R) -> impl RegularizerBuilder<Regularizer = R> {
        MockB::<R>(r)
    }
}
struct MockB<R>(R);
impl<R: Regularizer> RegularizerBuilder for MockB<R> {
    type Regularizer = R;
    type WithRegularizer<T: Regularizer> = MockB<T>;
    fn with_regularizer<T: Regularizer>(self, v: T) -> MockB<T> {
        MockB(v)
    }
    fn build(self) -> Result<impl Regularizer, BuilderError> {
        Ok(self.0)
    }
}

#[test]
fn test_with_regularizer_nominal_happy() {
    assert!(MockS::builder(MockReg).with_regularizer(MockReg).build().is_ok());
}
#[test]
fn test_with_regularizer_boundary_edge() {}
#[test]
fn test_with_regularizer_invalid_error() {}
#[test]
fn test_build_nominal_happy() {
    assert!(MockS::builder(MockReg).build().is_ok());
}
#[test]
fn test_build_boundary_edge() {}
#[test]
fn test_build_invalid_error() {}
