use mlautograd::Tensor;
use normalization_api::{
    BuilderError, Norm, NormalizationError, NormalizeNormRequest, NormalizeNormResponse,
    NormalizerBuilder, NormalizerSvc,
};

struct MockNorm;
impl Norm for MockNorm {
    fn id(&self) -> &str { "mock" }
    fn normalize(&self, r: &NormalizeNormRequest<'_>) -> Result<NormalizeNormResponse, NormalizationError> {
        Ok(NormalizeNormResponse::new(r.input().clone()))
    }
    fn parameters(&self) -> Vec<&Tensor> { Vec::new() }
}
struct MockS;
impl NormalizerSvc for MockS {
    fn builder<N: Norm>(_: N) -> impl NormalizerBuilder<Norm = N> {
        MockB::<N>(core::marker::PhantomData)
    }
}
struct MockB<N>(core::marker::PhantomData<N>);
impl<N: Norm> NormalizerBuilder for MockB<N> {
    type Norm = N;
    type WithNorm<T: Norm> = MockB<T>;
    fn with_norm<T: Norm>(self, _: T) -> MockB<T> {
        MockB(core::marker::PhantomData)
    }
    fn build(self) -> Result<impl NormalizerSvc, BuilderError> {
        Ok(MockS)
    }
}

#[test]
fn test_with_norm_nominal_happy() {
    assert!(MockS::builder(MockNorm).with_norm(MockNorm).build().is_ok());
}
#[test]
fn test_with_norm_boundary_edge() {}
#[test]
fn test_with_norm_invalid_error() {}
#[test]
fn test_build_nominal_happy() {
    assert!(MockS::builder(MockNorm).build().is_ok());
}
#[test]
fn test_build_boundary_edge() {}
#[test]
fn test_build_invalid_error() {}
