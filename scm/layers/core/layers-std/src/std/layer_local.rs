use mlautograd::gradient::add::unbroadcast;
use mlautograd::{tape, BackwardOp, MlResult, TapeEntry, Tensor};
use std::sync::atomic::AtomicBool;
use std::sync::Mutex;

pub(crate) struct LinearLocal {
    pub(crate) weight: Tensor,
    pub(crate) bias: Tensor,
}

impl LinearLocal {
    pub(crate) fn forward(&self, input: &Tensor) -> MlResult<Tensor> {
        let weight_t = self.weight.transpose_raw(-1, -2)?;
        let matmul_result = input.matmul_raw(&weight_t)?;
        let output = matmul_result.add_raw(&self.bias)?;
        if tape::is_recording() {
            tape::record_op(TapeEntry {
                backward_op: Box::new(LinearBackward {
                    input_shape: input.shape().to_vec(),
                    weight_shape: self.weight.shape().to_vec(),
                    bias_shape: self.bias.shape().to_vec(),
                }),
                output_id: output.id(),
                input_ids: vec![input.id(), self.weight.id(), self.bias.id()],
                saved_tensors: vec![input.clone(), self.weight.clone()],
            });
        }
        Ok(output)
    }
}

pub(crate) struct LinearBackward {
    input_shape: Vec<usize>,
    weight_shape: Vec<usize>,
    bias_shape: Vec<usize>,
}

impl BackwardOp for LinearBackward {
    fn name(&self) -> &str {
        "LinearBackward"
    }

    fn backward(&self, grad_output: &Tensor, saved: &[Tensor]) -> Vec<Tensor> {
        let input = &saved[0];
        let weight = &saved[1];
        let grad_input = unbroadcast(
            &grad_output.matmul_raw(weight).expect("linear grad_input"),
            &self.input_shape,
        );
        let grad_output_t = grad_output.transpose_raw(-1, -2).expect("transpose grad");
        let grad_weight = unbroadcast(
            &grad_output_t.matmul_raw(input).expect("linear grad_weight"),
            &self.weight_shape,
        );
        let grad_bias = unbroadcast(grad_output, &self.bias_shape);
        vec![grad_input, grad_weight, grad_bias]
    }
}

pub(crate) struct Conv1dLocal {
    pub(crate) weight: Tensor,
    pub(crate) bias: Tensor,
    pub(crate) in_channels: usize,
    pub(crate) out_channels: usize,
    pub(crate) kernel_size: usize,
    pub(crate) stride: usize,
    pub(crate) padding: usize,
    pub(crate) dilation: usize,
}

pub(crate) struct LayerNormLocal {
    pub(crate) gamma: Tensor,
    pub(crate) beta: Tensor,
    pub(crate) normalized_shape: Vec<usize>,
    pub(crate) eps: f32,
}

pub(crate) struct BatchNorm1dState {
    pub(crate) running_mean: Vec<f32>,
    pub(crate) running_var: Vec<f32>,
    pub(crate) training: bool,
}

pub(crate) struct BatchNorm1dLocal {
    pub(crate) gamma: Tensor,
    pub(crate) beta: Tensor,
    pub(crate) state: Mutex<BatchNorm1dState>,
    pub(crate) num_features: usize,
    pub(crate) eps: f32,
    pub(crate) momentum: f32,
}

pub(crate) struct DropoutLocal {
    pub(crate) p: f32,
    pub(crate) training: AtomicBool,
}

pub(crate) struct LoraLinearLocal {
    pub(crate) base_weight: Tensor,
    pub(crate) base_bias: Option<Tensor>,
    pub(crate) lora_a: Tensor,
    pub(crate) lora_b: Tensor,
    pub(crate) scale: f32,
    pub(crate) dropout: Option<DropoutLocal>,
    pub(crate) training: AtomicBool,
}
