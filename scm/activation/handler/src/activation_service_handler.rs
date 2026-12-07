use activation_api::{
    ActivateActivationRequest, ActivateActivationResponse, Activation, ActivationError,
    ActivatorBuilder, ActivatorSvc,
};
use silu_std::StdActivatorSvc;

/// Stateless dispatch handler routing `Activation` operations to [`StdActivatorSvc`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ActivationServiceHandler;

impl ActivationServiceHandler {
    /// Dispatches `activate` through [`StdActivatorSvc`].
    pub fn activate<A: Activation>(
        provider: A,
        req: &ActivateActivationRequest<'_>,
    ) -> Result<ActivateActivationResponse, ActivationError> {
        let act = StdActivatorSvc::<()>::builder(provider).build()?;
        act.activate(req)
    }
}
