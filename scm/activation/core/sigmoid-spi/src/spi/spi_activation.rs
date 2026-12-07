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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sigmoid_numerical_values() {
        let x = Tensor::from_vec(vec![0.0, 2.0, -2.0], vec![1, 3]).expect("tensor");
        let y = SpiActivation.activate(&ActivateActivationRequest::new(&x)).expect("sigmoid").output().to_vec();
        assert!((y[0] - 0.5).abs() < 1e-6);
        assert!((y[1] - (1.0 / (1.0 + (-2.0_f32).exp()))).abs() < 1e-5);
        assert!((y[2] - (1.0 / (1.0 + 2.0_f32.exp()))).abs() < 1e-5);
    }
}
