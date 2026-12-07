use mlautograd::gradient::tanh::TanhBackward;
use mlautograd::{tape, TapeEntry, Tensor};
use activation_api::{
    ActivateActivationRequest, ActivateActivationResponse, Activation, ActivationError,
};

#[derive(Default)]
pub(crate) struct SpiActivation;

impl Activation for SpiActivation {
    fn id(&self) -> &str {
        "tanh"
    }

    fn activate(
        &self,
        request: &ActivateActivationRequest<'_>,
    ) -> Result<ActivateActivationResponse, ActivationError> {
        let input = request.input();
        let output = Tensor::new(input.inner().tanh(), false);
        if tape::is_recording() {
            tape::record_op(TapeEntry {
                backward_op: Box::new(TanhBackward),
                output_id: output.id(),
                input_ids: vec![input.id()],
                saved_tensors: vec![output.clone()],
            });
        }
        Ok(ActivateActivationResponse::new(output))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tanh_numerical_values() {
        let x = Tensor::from_vec(vec![0.0, 1.0, -1.0], vec![1, 3]).expect("tensor");
        let y = SpiActivation.activate(&ActivateActivationRequest::new(&x)).expect("tanh").output().to_vec();
        assert!(y[0].abs() < 1e-6);
        assert!((y[1] - 1.0_f32.tanh()).abs() < 1e-5);
        assert!((y[2] - (-1.0_f32).tanh()).abs() < 1e-5);
    }
}
