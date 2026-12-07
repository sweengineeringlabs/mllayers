use sigmoid_spi::SpiActivatorSvc;
use activation_api::{
    ActivateActivationRequest, ActivateActivationResponse, Activation, ActivationError,
    ActivatorBuilder, ActivatorSvc,
};

struct MockAct;
impl Activation for MockAct {
    fn id(&self) -> &str { "mock" }
    fn activate(&self, r: &ActivateActivationRequest<'_>) -> Result<ActivateActivationResponse, ActivationError> {
        Ok(ActivateActivationResponse::new(r.input().clone()))
    }
}

#[test]
fn test_with_activation_nominal_happy() {
    assert!(<SpiActivatorSvc as ActivatorSvc>::builder(MockAct).with_activation(MockAct).build().is_ok());
}
#[test]
fn test_with_activation_boundary_edge() {}
#[test]
fn test_with_activation_invalid_error() {}
#[test]
fn test_build_nominal_happy() {
    assert!(<SpiActivatorSvc as ActivatorSvc>::builder(MockAct).build().is_ok());
}
#[test]
fn test_build_boundary_edge() {}
#[test]
fn test_build_invalid_error() {}
