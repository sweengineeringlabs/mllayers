use mlautograd::Tensor;
use normalization_api::{Norm, NormalizationError, NormalizeNormRequest, NormalizeNormResponse};

struct SpiE2eNorm;
impl Norm for SpiE2eNorm {
    fn id(&self) -> &str { "e2e_bn" }
    fn normalize(&self, r: &NormalizeNormRequest<'_>) -> Result<NormalizeNormResponse, NormalizationError> {
        if r.input().numel() == 0 {
            return Err(NormalizationError::InvalidConfig("empty".to_owned()));
        }
        Ok(NormalizeNormResponse::new(r.input().clone()))
    }
    fn parameters(&self) -> Vec<&Tensor> { Vec::new() }
}

#[test]
fn test_normalize_nominal_happy() {
    let x = Tensor::zeros([1, 4]);
    assert_eq!(SpiE2eNorm.normalize(&NormalizeNormRequest::new(&x)).unwrap().output().shape(), &[1, 4]);
}
#[test]
fn test_normalize_boundary_edge() {
    let x = Tensor::zeros([1, 1]);
    assert_eq!(SpiE2eNorm.normalize(&NormalizeNormRequest::new(&x)).unwrap().output().shape(), &[1, 1]);
}
#[test]
fn test_normalize_invalid_error() {
    let x = Tensor::zeros([0]);
    assert!(SpiE2eNorm.normalize(&NormalizeNormRequest::new(&x)).is_err());
}
