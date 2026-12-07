use mlautograd::Tensor;
use regularization_api::{
    RegularizationError, RegularizeRegularizerRequest, RegularizeRegularizerResponse, Regularizer,
};

struct E2eReg;
impl Regularizer for E2eReg {
    fn id(&self) -> &str { "e2e_dropout" }
    fn regularize(&self, r: &RegularizeRegularizerRequest<'_>) -> Result<RegularizeRegularizerResponse, RegularizationError> {
        if r.input().numel() == 0 {
            return Err(RegularizationError::InvalidConfig("empty".to_owned()));
        }
        Ok(RegularizeRegularizerResponse::new(r.input().clone()))
    }
}

#[test]
fn test_regularize_nominal_happy() {
    let x = Tensor::zeros([1, 4]);
    assert_eq!(E2eReg.regularize(&RegularizeRegularizerRequest::new(&x)).unwrap().output().shape(), &[1, 4]);
}
#[test]
fn test_regularize_boundary_edge() {
    let x = Tensor::zeros([1, 1]);
    assert_eq!(E2eReg.regularize(&RegularizeRegularizerRequest::new(&x)).unwrap().output().shape(), &[1, 1]);
}
#[test]
fn test_regularize_invalid_error() {
    let x = Tensor::zeros([0]);
    assert!(E2eReg.regularize(&RegularizeRegularizerRequest::new(&x)).is_err());
}
