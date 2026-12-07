use mlautograd::gradient::sigmoid::SigmoidBackward;
use mlautograd::{tape, TapeEntry, Tensor};
use activation_api::{
    ActivateActivationRequest, ActivateActivationResponse, Activation, ActivationError,
};

#[derive(Default)]
pub(crate) struct SpiActivation;

impl Activation for SpiActivation {
    fn id(&self) -> &str {
        "sigmoid"
    }

    fn activate(
        &self,
        request: &ActivateActivationRequest<'_>,
    ) -> Result<ActivateActivationResponse, ActivationError> {
        let input = request.input();
        let output = Tensor::new(input.inner().sigmoid(), false);
        if tape::is_recording() {
            tape::record_op(TapeEntry {
                backward_op: Box::new(SigmoidBackward),
                output_id: output.id(),
                input_ids: vec![input.id()],
                saved_tensors: vec![output.clone()],
            });
        }
        Ok(ActivateActivationResponse::new(output))
    }
}
