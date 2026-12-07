use super::activation_local::GeluBackward;
use activation_api::{
    ActivateActivationRequest, ActivateActivationResponse, Activation, ActivationError,
};
use mlautograd::{tape, TapeEntry, Tensor};

#[derive(Default)]
pub(crate) struct SpiActivation;

impl Activation for SpiActivation {
    fn id(&self) -> &str {
        "gelu"
    }

    fn activate(
        &self,
        request: &ActivateActivationRequest<'_>,
    ) -> Result<ActivateActivationResponse, ActivationError> {
        let input = request.input();
        let sqrt_2_over_pi = (2.0_f32 / std::f32::consts::PI).sqrt();
        let output_data: Vec<f32> = input
            .to_vec()
            .into_iter()
            .map(|x| 0.5 * x * (1.0 + (sqrt_2_over_pi * (x + 0.044715 * x * x * x)).tanh()))
            .collect();
        let output = Tensor::from_vec(output_data, input.shape().to_vec())
            .map_err(|e| ActivationError::InvalidConfig(e.to_string()))?;
        if tape::is_recording() {
            tape::record_op(TapeEntry {
                backward_op: Box::new(GeluBackward),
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

    #[test]
    fn test_gelu_numerical_values() {
        let x = Tensor::from_vec(vec![-1.0, 0.0, 1.0], vec![1, 3]).expect("tensor");
        let y = SpiActivation.activate(&ActivateActivationRequest::new(&x)).expect("gelu").output().to_vec();
        assert!((y[0] - (-0.1588)).abs() < 1e-3);
        assert!(y[1].abs() < 1e-6);
        assert!((y[2] - 0.8412).abs() < 1e-3);
    }
}
