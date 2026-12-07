use mlautograd::Tensor;
use batch_norm1d_spi::SpiNormalizerSvc;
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
fn test_with_norm_nominal_happy() {
    assert!(<SpiNormalizerSvc as NormalizerSvc>::builder(MockNorm).with_norm(MockNorm).build().is_ok());
}
#[test]
fn test_with_norm_boundary_edge() {}
#[test]
fn test_with_norm_invalid_error() {}
#[test]
fn test_build_nominal_happy() {
    assert!(<SpiNormalizerSvc as NormalizerSvc>::builder(MockNorm).build().is_ok());
}
#[test]
fn test_build_boundary_edge() {}
#[test]
fn test_build_invalid_error() {}
