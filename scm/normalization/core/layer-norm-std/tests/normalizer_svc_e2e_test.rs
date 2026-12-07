use mlautograd::Tensor;
use layer_norm_std::StdNormalizerSvc;
use normalization_api::{
    Norm, NormalizationError, NormalizeNormRequest, NormalizeNormResponse, NormalizerBuilder,
    NormalizerSvc,
};

struct MockNorm;
impl Norm for MockNorm {
    fn id(&self) -> &str { "mock" }
    fn normalize(&self, r: &NormalizeNormRequest<'_>) -> Result<NormalizeNormResponse, NormalizationError> {
        Ok(NormalizeNormResponse::new(r.input().clone()))
    }
    fn parameters(&self) -> Vec<&Tensor> { Vec::new() }
}

#[test]
fn test_builder_nominal_happy() {
    assert!(<StdNormalizerSvc as NormalizerSvc>::builder(MockNorm).build().is_ok());
}
#[test]
fn test_builder_boundary_edge() {
    let _ = StdNormalizerSvc::default();
}
#[test]
fn test_builder_invalid_error() {
    let _ = <StdNormalizerSvc as NormalizerSvc>::builder::<MockNorm>;
}
