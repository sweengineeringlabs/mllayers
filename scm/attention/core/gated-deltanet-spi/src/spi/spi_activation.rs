use activation_api::{
    ActivateActivationRequest, ActivateActivationResponse, Activation, ActivationError,
};
use mlautograd::Tensor;

pub(crate) struct SpiActivation;

impl Activation for SpiActivation {
    fn id(&self) -> &str {
        "sigmoid"
    }

    fn activate(
        &self,
        request: &ActivateActivationRequest<'_>,
    ) -> Result<ActivateActivationResponse, ActivationError> {
        Ok(ActivateActivationResponse::new(Tensor::new(
            request.input().inner().sigmoid(),
            false,
        )))
    }
}
