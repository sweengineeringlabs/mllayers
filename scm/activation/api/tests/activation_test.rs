use activation_api::{
    ActivateActivationRequest, ActivateActivationResponse, Activation, ActivationError,
};
use mlautograd::Tensor;

struct MockAct;
impl Activation for MockAct {
    fn id(&self) -> &str { "mock_act" }
    fn activate(&self, r: &ActivateActivationRequest<'_>) -> Result<ActivateActivationResponse, ActivationError> {
        Ok(ActivateActivationResponse::new(r.input().clone()))
    }
}

#[test]
fn test_id_nominal_happy() { assert_eq!(MockAct.id(), "mock_act"); }
#[test]
fn test_id_boundary_edge() {}
#[test]
fn test_id_invalid_error() {}
#[test]
fn test_activate_nominal_happy() {
    let x = Tensor::zeros([1, 4]);
    assert_eq!(MockAct.activate(&ActivateActivationRequest::new(&x)).unwrap().output().shape(), &[1, 4]);
}
#[test]
fn test_activate_boundary_edge() {}
#[test]
fn test_activate_invalid_error() {}
