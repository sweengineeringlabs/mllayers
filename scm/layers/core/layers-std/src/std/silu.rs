/// SiLU (Swish) activation function.
pub struct Silu;

impl Silu {
    pub fn new() -> Self {
        Self
    }

    /// Element-wise SiLU derivative: computes `f'(x) * grad` for the SiLU (Swish) activation.
    pub fn grad_elem(x: f32, grad: f32) -> f32 {
        let sig = 1.0 / (1.0 + (-x).exp());
        let d_silu = sig * (1.0 + x * (1.0 - sig));
        grad * d_silu
    }
}

impl Default for Silu {
    fn default() -> Self {
        Self::new()
    }
}

use mlautograd::{MlError, MlResult, Tensor, TapeEntry, tape};
use mllayers_api::Layer;


impl Layer for Silu {
    fn forward(&mut self, input: &Tensor) -> MlResult<Tensor> {
        let x_data = input.to_vec();

        let output_data: Vec<f32> = x_data
            .iter()
            .map(|&x| {
                let sig = 1.0 / (1.0 + (-x).exp());
                x * sig
            })
            .collect();

        let output = Tensor::from_vec(output_data, input.shape().to_vec())
            .map_err(MlError::TensorError)?;

        if tape::is_recording() {
            let entry = TapeEntry {
                backward_op: Box::new(SiluBackward),
                output_id: output.id(),
                input_ids: vec![input.id()],
                saved_tensors: vec![input.clone()],
            };
            tape::record_op(entry);
        }

        Ok(output)
    }

    fn parameters(&self) -> Vec<&Tensor> { vec![] }
    fn parameters_mut(&mut self) -> Vec<&mut Tensor> { vec![] }
}

#[cfg(test)]
mod tests {
    use super::*;

    // @covers: forward
    #[test]
    fn test_forward_maps_zero_to_zero() {
        let mut silu = Silu::new();
        let input = Tensor::from_vec(vec![0.0], vec![1]).expect("input");
        let output = silu.forward(&input).expect("forward");
        assert!(output.to_vec()[0].abs() < 1e-6);
    }

    // @covers: parameters
    #[test]
    fn test_parameters_returns_empty_vec() {
        let silu = Silu::new();
        assert!(silu.parameters().is_empty());
    }
}


use mlautograd::BackwardOp;

pub(crate) struct SiluBackward;

impl BackwardOp for SiluBackward {
    fn name(&self) -> &str {
        std::any::type_name::<Self>().split("::").last().unwrap_or("SiluBackward")
    }

    fn backward(&self, grad_output: &Tensor, saved: &[Tensor]) -> Vec<Tensor> {
        let input = &saved[0];
        let x_data = input.to_vec();
        let grad_data = grad_output.to_vec();

        let grad_input: Vec<f32> = x_data
            .iter()
            .zip(grad_data.iter())
            .map(|(&x, &g)| Silu::grad_elem(x, g))
            .collect();

        let result =
            Tensor::from_vec(grad_input, input.shape().to_vec()).expect("silu backward from_vec");
        vec![result]
    }
}

#[cfg(test)]
mod tests_backward {
    use super::*;

    // @covers: backward
    #[test]
    fn test_backward_output_shape_matches_input() {
        let op = SiluBackward;
        let input = Tensor::from_vec(vec![0.0, 1.0, -1.0], vec![3]).expect("input");
        let grad = Tensor::ones(vec![3]);
        let grads = op.backward(&grad, &[input]);
        assert_eq!(grads[0].shape(), &[3]);
    }
}