use mlautograd::Tensor;
use regularization_api::{
    RegularizationError, RegularizeRegularizerRequest, RegularizeRegularizerResponse, Regularizer,
};

struct MockReg;
impl Regularizer for MockReg {
    fn id(&self) -> &str { "mock_reg" }
    fn regularize(&self, r: &RegularizeRegularizerRequest<'_>) -> Result<RegularizeRegularizerResponse, RegularizationError> {
        Ok(RegularizeRegularizerResponse::new(r.input().clone()))
    }
}

#[test]
fn test_id_nominal_happy() { assert_eq!(MockReg.id(), "mock_reg"); }
#[test]
fn test_id_boundary_edge() {}
#[test]
fn test_id_invalid_error() {}
#[test]
fn test_regularize_nominal_happy() {
    let x = Tensor::zeros([1, 4]);
    assert_eq!(MockReg.regularize(&RegularizeRegularizerRequest::new(&x)).unwrap().output().shape(), &[1, 4]);
}
#[test]
fn test_regularize_boundary_edge() {}
#[test]
fn test_regularize_invalid_error() {}
