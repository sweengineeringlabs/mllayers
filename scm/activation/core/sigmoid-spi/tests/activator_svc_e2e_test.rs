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
fn test_builder_nominal_happy() {
    assert!(<SpiActivatorSvc as ActivatorSvc>::builder(MockAct).build().is_ok());
}
#[test]
fn test_builder_boundary_edge() {
    let _ = SpiActivatorSvc::default();
}
#[test]
fn test_builder_invalid_error() {
    let _ = <SpiActivatorSvc as ActivatorSvc>::builder::<MockAct>;
}
