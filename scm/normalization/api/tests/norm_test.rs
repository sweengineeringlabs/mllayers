use mlautograd::Tensor;
use normalization_api::{Norm, NormalizationError, NormalizeNormRequest, NormalizeNormResponse};

struct MockNorm;
impl Norm for MockNorm {
    fn id(&self) -> &str { "mock_norm" }
    fn normalize(&self, r: &NormalizeNormRequest<'_>) -> Result<NormalizeNormResponse, NormalizationError> {
        Ok(NormalizeNormResponse::new(r.input().clone()))
    }
    fn parameters(&self) -> Vec<&Tensor> { Vec::new() }
}

#[test]
fn test_id_nominal_happy() { assert_eq!(MockNorm.id(), "mock_norm"); }
#[test]
fn test_id_boundary_edge() {}
#[test]
fn test_id_invalid_error() {}
#[test]
fn test_normalize_nominal_happy() {
    let x = Tensor::zeros([1, 4]);
    assert_eq!(MockNorm.normalize(&NormalizeNormRequest::new(&x)).unwrap().output().shape(), &[1, 4]);
}
#[test]
fn test_normalize_boundary_edge() {}
#[test]
fn test_normalize_invalid_error() {}
#[test]
fn test_parameters_nominal_happy() { assert!(MockNorm.parameters().is_empty()); }
#[test]
fn test_parameters_boundary_edge() {}
#[test]
fn test_parameters_invalid_error() {}
