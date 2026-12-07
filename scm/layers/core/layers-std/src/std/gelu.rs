/// GELU activation function (approximate).
pub struct Gelu;

impl Gelu {
    pub fn new() -> Self {
        Self
    }

    /// Element-wise GELU derivative: computes `f'(x) * grad` for the approximate GELU.
    pub fn grad_elem(x: f32, grad: f32) -> f32 {
        let sqrt_2_over_pi = (2.0_f32 / std::f32::consts::PI).sqrt();
        let x3 = x * x * x;
        let inner = sqrt_2_over_pi * (x + 0.044715 * x3);
        let tanh_inner = inner.tanh();
        let sech2 = 1.0 - tanh_inner * tanh_inner;
        let d_inner = sqrt_2_over_pi * (1.0 + 3.0 * 0.044715 * x * x);
        let d_gelu = 0.5 * (1.0 + tanh_inner) + 0.5 * x * sech2 * d_inner;
        grad * d_gelu
    }
}

impl Default for Gelu {
    fn default() -> Self {
        Self::new()
    }
}

use mlautograd::{MlError, MlResult, Tensor, TapeEntry, tape};
use mllayers_api::Layer;


impl Layer for Gelu {
    fn forward(&mut self, input: &Tensor) -> MlResult<Tensor> {
        let x_data = input.to_vec();

        let output_data: Vec<f32> = x_data
            .iter()
            .map(|&x| {
                let sqrt_2_over_pi: f32 = (2.0_f32 / std::f32::consts::PI).sqrt();
                let inner = sqrt_2_over_pi * (x + 0.044715 * x * x * x);
                0.5 * x * (1.0 + inner.tanh())
            })
            .collect();

        let output = Tensor::from_vec(output_data, input.shape().to_vec())
            .map_err(MlError::TensorError)?;

        if tape::is_recording() {
            let entry = TapeEntry {
                backward_op: Box::new(GeluBackward),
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
        let mut gelu = Gelu::new();
        let input = Tensor::from_vec(vec![0.0], vec![1]).expect("input");
        let output = gelu.forward(&input).expect("forward");
        assert!(output.to_vec()[0].abs() < 1e-6);
    }

    // @covers: parameters
    #[test]
    fn test_parameters_returns_empty_vec() {
        let gelu = Gelu::new();
        assert!(gelu.parameters().is_empty());
    }
}


use mlautograd::BackwardOp;

pub(crate) struct GeluBackward;

impl BackwardOp for GeluBackward {
    fn name(&self) -> &str {
        std::any::type_name::<Self>().split("::").last().unwrap_or("GeluBackward")
    }

    fn backward(&self, grad_output: &Tensor, saved: &[Tensor]) -> Vec<Tensor> {
        let input = &saved[0];
        let x_data = input.to_vec();
        let grad_data = grad_output.to_vec();

        let grad_input: Vec<f32> = x_data
            .iter()
            .zip(grad_data.iter())
            .map(|(&x, &g)| Gelu::grad_elem(x, g))
            .collect();

        let result =
            Tensor::from_vec(grad_input, input.shape().to_vec()).expect("gelu backward from_vec");
        vec![result]
    }
}

#[cfg(test)]
mod tests_backward {
    use super::*;

    // @covers: backward
    #[test]
    fn test_backward_output_shape_matches_input() {
        let op = GeluBackward;
        let input = Tensor::from_vec(vec![0.0, 1.0, -1.0], vec![3]).expect("input");
        let grad = Tensor::ones(vec![3]);
        let grads = op.backward(&grad, &[input]);
        assert_eq!(grads[0].shape(), &[3]);
    }
}