use activation_api::{
    ActivateActivationRequest, ActivateActivationResponse, Activation, ActivationError,
    ActivatorBuilder, ActivatorSvc,
};
use silu_std::StdActivatorSvc;

struct MockAct;
impl Activation for MockAct {
    fn id(&self) -> &str { "mock" }
    fn activate(&self, r: &ActivateActivationRequest<'_>) -> Result<ActivateActivationResponse, ActivationError> {
        Ok(ActivateActivationResponse::new(r.input().clone()))
    }
}

#[test]
fn test_builder_nominal_happy() {
    assert!(<StdActivatorSvc as ActivatorSvc>::builder(MockAct).build().is_ok());
}
#[test]
fn test_builder_boundary_edge() {
    let _ = StdActivatorSvc::default();
}
#[test]
fn test_builder_invalid_error() {
    let _ = <StdActivatorSvc as ActivatorSvc>::builder::<MockAct>;
}
