use super::activation_local::SoftmaxBackward;
use activation_api::{
    ActivateActivationRequest, ActivateActivationResponse, Activation, ActivationError,
};
use mlautograd::{tape, TapeEntry, Tensor};

#[derive(Default)]
pub(crate) struct SpiActivation;

impl Activation for SpiActivation {
    fn id(&self) -> &str {
        "softmax"
    }

    fn activate(
        &self,
        request: &ActivateActivationRequest<'_>,
    ) -> Result<ActivateActivationResponse, ActivationError> {
        let input = request.input();
        let shape = input.shape().to_vec();
        let last_dim = shape.last().copied().unwrap_or(0);
        if last_dim == 0 || input.numel() == 0 {
            return Err(ActivationError::InvalidConfig(
                "softmax input must be non-empty".to_owned(),
            ));
        }
        let data = input.to_vec();
        let rows = data.len() / last_dim;
        let mut out = vec![0.0_f32; data.len()];
        for r in 0..rows {
            let start = r * last_dim;
            let row = &data[start..start + last_dim];
            let max_val = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0_f32;
            for j in 0..last_dim {
                let e = (row[j] - max_val).exp();
                out[start + j] = e;
                sum += e;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for j in 0..last_dim {
                out[start + j] *= inv;
            }
        }
        let output = Tensor::from_vec(out, shape)
            .map_err(|e| ActivationError::InvalidConfig(e.to_string()))?;
        if tape::is_recording() {
            tape::record_op(TapeEntry {
                backward_op: Box::new(SoftmaxBackward { last_dim }),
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
    fn test_softmax_numerical_probabilities_and_stability() {
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![1, 3]).expect("x");
        let y = SpiActivation
            .activate(&ActivateActivationRequest::new(&x))
            .expect("softmax")
            .output()
            .to_vec();
        let sum: f32 = y.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(y[0] < y[1] && y[1] < y[2]);

        let shifted = Tensor::from_vec(vec![1001.0, 1002.0, 1003.0], vec![1, 3]).expect("shifted");
        let y_shifted = SpiActivation
            .activate(&ActivateActivationRequest::new(&shifted))
            .expect("shifted")
            .output()
            .to_vec();
        for (a, b) in y.iter().zip(y_shifted.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }
}
