use activation_api::{
    ActivateActivationRequest, ActivateActivationResponse, Activation, ActivationError,
};
use mlautograd::Tensor;

struct E2eAct;
impl Activation for E2eAct {
    fn id(&self) -> &str { "e2e_gelu" }
    fn activate(&self, r: &ActivateActivationRequest<'_>) -> Result<ActivateActivationResponse, ActivationError> {
        if r.input().numel() == 0 {
            return Err(ActivationError::InvalidConfig("empty".to_owned()));
        }
        Ok(ActivateActivationResponse::new(r.input().clone()))
    }
}

#[test]
fn test_activate_nominal_happy() {
    let x = Tensor::zeros([1, 4]);
    assert_eq!(E2eAct.activate(&ActivateActivationRequest::new(&x)).unwrap().output().shape(), &[1, 4]);
}
#[test]
fn test_activate_boundary_edge() {
    let x = Tensor::zeros([1, 1]);
    assert_eq!(E2eAct.activate(&ActivateActivationRequest::new(&x)).unwrap().output().shape(), &[1, 1]);
}
#[test]
fn test_activate_invalid_error() {
    let x = Tensor::zeros([0]);
    assert!(E2eAct.activate(&ActivateActivationRequest::new(&x)).is_err());
}
