use mlautograd::{tape, ReLUBackward, TapeEntry};
use activation_api::{
    ActivateActivationRequest, ActivateActivationResponse, Activation, ActivationError,
};

#[derive(Default)]
pub(crate) struct SpiActivation;

impl Activation for SpiActivation {
    fn id(&self) -> &str {
        "relu"
    }

    fn activate(
        &self,
        request: &ActivateActivationRequest<'_>,
    ) -> Result<ActivateActivationResponse, ActivationError> {
        let input = request.input();
        let output = input.relu_raw();
        if tape::is_recording() {
            tape::record_op(TapeEntry {
                backward_op: Box::new(ReLUBackward),
                output_id: output.id(),
                input_ids: vec![input.id()],
                saved_tensors: vec![input.clone()],
            });
        }
        Ok(ActivateActivationResponse::new(output))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlautograd::Tensor;

    #[test]
    fn test_relu_numerical_values() {
        let x = Tensor::from_vec(vec![-3.0, 0.0, 2.5], vec![1, 3]).expect("tensor");
        let y = SpiActivation.activate(&ActivateActivationRequest::new(&x)).expect("relu").output().to_vec();
        assert_eq!(y, vec![0.0, 0.0, 2.5]);
    }
}
