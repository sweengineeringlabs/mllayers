use super::activation_local::SiluBackward;
use activation_api::{
    ActivateActivationRequest, ActivateActivationResponse, Activation, ActivationError,
};
use mlautograd::{tape, TapeEntry, Tensor};

#[derive(Default)]
pub(crate) struct StdActivation;

impl Activation for StdActivation {
    fn id(&self) -> &str {
        "silu"
    }

    fn activate(
        &self,
        request: &ActivateActivationRequest<'_>,
    ) -> Result<ActivateActivationResponse, ActivationError> {
        let input = request.input();
        let output_data: Vec<f32> = input
            .to_vec()
            .into_iter()
            .map(|x| x * (1.0 / (1.0 + (-x).exp())))
            .collect();
        let output = Tensor::from_vec(output_data, input.shape().to_vec())
            .map_err(|e| ActivationError::InvalidConfig(e.to_string()))?;
        if tape::is_recording() {
            tape::record_op(TapeEntry {
                backward_op: Box::new(SiluBackward),
                output_id: output.id(),
                input_ids: vec![input.id()],
                saved_tensors: vec![input.clone()],
            });
        }
        Ok(ActivateActivationResponse::new(output))
    }
}
