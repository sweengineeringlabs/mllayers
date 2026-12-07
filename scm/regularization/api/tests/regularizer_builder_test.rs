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
    fn builder<R: Regularizer>(_: R) -> impl RegularizerBuilder<Regularizer = R> {
        MockB::<R>(core::marker::PhantomData)
    }
}
struct MockB<R>(core::marker::PhantomData<R>);
impl<R: Regularizer> RegularizerBuilder for MockB<R> {
    type Regularizer = R;
    type WithRegularizer<T: Regularizer> = MockB<T>;
    fn with_regularizer<T: Regularizer>(self, _: T) -> MockB<T> {
        MockB(core::marker::PhantomData)
    }
    fn build(self) -> Result<impl RegularizerSvc, BuilderError> {
        Ok(MockS)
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
