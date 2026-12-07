use super::layer_local::{
    BatchNorm1dLocal, Conv1dLocal, DropoutLocal, LayerNormLocal, LinearLocal, LoraLinearLocal,
};
use mlautograd::gradient::add::unbroadcast;
use mlautograd::gradient::sigmoid::SigmoidBackward;
use mlautograd::gradient::tanh::TanhBackward;
use mlautograd::{tape, BackwardOp, MlError, MlResult, ReLUBackward, TapeEntry, Tensor};
use mllayer_api::{ForwardLayerRequest, ForwardLayerResponse, Layer, LayerError};
use rand::Rng;
use std::sync::atomic::Ordering;

/// Standard pure-Rust neural network layer implementations.
pub(crate) enum StdLayer {
    Linear(LinearLocal),
    Conv1d(Conv1dLocal),
    LoraLinear(LoraLinearLocal),
    LayerNorm(LayerNormLocal),
    BatchNorm1d(BatchNorm1dLocal),
    Dropout(DropoutLocal),
    Relu,
    Gelu,
    Silu,
    Sigmoid,
    Tanh,
    Sequential(Vec<StdLayer>),
}

impl StdLayer {
    fn forward_relu(input: &Tensor) -> MlResult<Tensor> {
        let output = input.relu_raw();
        if tape::is_recording() {
            tape::record_op(TapeEntry {
                backward_op: Box::new(ReLUBackward),
                output_id: output.id(),
                input_ids: vec![input.id()],
                saved_tensors: vec![input.clone()],
            });
        }
        Ok(output)
    }

    fn forward_sigmoid(input: &Tensor) -> MlResult<Tensor> {
        let output = Tensor::new(input.inner().sigmoid(), false);
        if tape::is_recording() {
            tape::record_op(TapeEntry {
                backward_op: Box::new(SigmoidBackward),
                output_id: output.id(),
                input_ids: vec![input.id()],
                saved_tensors: vec![output.clone()],
            });
        }
        Ok(output)
    }

    fn forward_tanh(input: &Tensor) -> MlResult<Tensor> {
        let output = Tensor::new(input.inner().tanh(), false);
        if tape::is_recording() {
            tape::record_op(TapeEntry {
                backward_op: Box::new(TanhBackward),
                output_id: output.id(),
                input_ids: vec![input.id()],
                saved_tensors: vec![output.clone()],
            });
        }
        Ok(output)
    }

    fn forward_gelu(input: &Tensor) -> MlResult<Tensor> {
        let sqrt_2_over_pi = (2.0_f32 / std::f32::consts::PI).sqrt();
        let output_data: Vec<f32> = input
            .to_vec()
            .into_iter()
            .map(|x| 0.5 * x * (1.0 + (sqrt_2_over_pi * (x + 0.044715 * x * x * x)).tanh()))
            .collect();
        let output = Tensor::from_vec(output_data, input.shape().to_vec()).map_err(MlError::TensorError)?;
        if tape::is_recording() {
            tape::record_op(TapeEntry {
                backward_op: Box::new(GeluBackward),
                output_id: output.id(),
                input_ids: vec![input.id()],
                saved_tensors: vec![input.clone()],
            });
        }
        Ok(output)
    }
}

impl Layer for StdLayer {
    fn forward(
        &self,
        request: &ForwardLayerRequest<'_>,
    ) -> Result<ForwardLayerResponse, LayerError> {
        let input = request.input();
        let output = match self {
            Self::Linear(l) => l.forward(input)?,
            Self::Conv1d(c) => Self::forward_conv1d(c, input)?,
            Self::LoraLinear(l) => Self::forward_lora_linear(l, input)?,
            Self::LayerNorm(ln) => Self::forward_layer_norm(ln, input)?,
            Self::BatchNorm1d(bn) => Self::forward_batch_norm1d(bn, input)?,
            Self::Dropout(d) => Self::forward_dropout(d, input)?,
            Self::Relu => Self::forward_relu(input)?,
            Self::Gelu => Self::forward_gelu(input)?,
            Self::Silu => Self::forward_silu(input)?,
            Self::Sigmoid => Self::forward_sigmoid(input)?,
            Self::Tanh => Self::forward_tanh(input)?,
            Self::Sequential(layers) => {
                let mut x = input.clone();
                for layer in layers {
                    x = layer
                        .forward(&ForwardLayerRequest::new(&x))?
                        .output()
                        .clone();
                }
                x
            }
        };
        Ok(ForwardLayerResponse::new(output))
    }

    fn parameters(&self) -> Vec<&Tensor> {
        match self {
            Self::Linear(l) => vec![&l.weight, &l.bias],
            Self::Conv1d(c) => vec![&c.weight, &c.bias],
            Self::LoraLinear(l) => vec![&l.lora_a, &l.lora_b],
            Self::LayerNorm(ln) => vec![&ln.gamma, &ln.beta],
            Self::BatchNorm1d(bn) => vec![&bn.gamma, &bn.beta],
            Self::Dropout(_)
            | Self::Relu
            | Self::Gelu
            | Self::Silu
            | Self::Sigmoid
            | Self::Tanh => vec![],
            Self::Sequential(layers) => layers.iter().flat_map(|l| l.parameters()).collect(),
        }
    }
}

pub(crate) struct GeluBackward;
impl BackwardOp for GeluBackward {
    fn name(&self) -> &str {
        "GeluBackward"
    }
    fn backward(&self, grad_output: &Tensor, saved: &[Tensor]) -> Vec<Tensor> {
        let input = &saved[0];
        let sqrt_2_over_pi = (2.0_f32 / std::f32::consts::PI).sqrt();
        let grad_input: Vec<f32> = input
            .to_vec()
            .into_iter()
            .zip(grad_output.to_vec())
            .map(|(x, g)| {
                let inner = sqrt_2_over_pi * (x + 0.044715 * x * x * x);
                let tanh_inner = inner.tanh();
                let sech2 = 1.0 - tanh_inner * tanh_inner;
                let d_inner = sqrt_2_over_pi * (1.0 + 3.0 * 0.044715 * x * x);
                g * (0.5 * (1.0 + tanh_inner) + 0.5 * x * sech2 * d_inner)
            })
            .collect();
        vec![Tensor::from_vec(grad_input, input.shape().to_vec()).expect("gelu backward")]
    }
}

impl StdLayer {
    fn forward_silu(input: &Tensor) -> MlResult<Tensor> {
    let output_data: Vec<f32> = input
        .to_vec()
        .into_iter()
        .map(|x| x * (1.0 / (1.0 + (-x).exp())))
        .collect();
    let output = Tensor::from_vec(output_data, input.shape().to_vec()).map_err(MlError::TensorError)?;
    if tape::is_recording() {
        tape::record_op(TapeEntry {
            backward_op: Box::new(SiluBackward),
            output_id: output.id(),
            input_ids: vec![input.id()],
            saved_tensors: vec![input.clone()],
        });
    }
        Ok(output)
    }
}

pub(crate) struct SiluBackward;
impl BackwardOp for SiluBackward {
    fn name(&self) -> &str {
        "SiluBackward"
    }
    fn backward(&self, grad_output: &Tensor, saved: &[Tensor]) -> Vec<Tensor> {
        let input = &saved[0];
        let grad_input: Vec<f32> = input
            .to_vec()
            .into_iter()
            .zip(grad_output.to_vec())
            .map(|(x, g)| {
                let sig = 1.0 / (1.0 + (-x).exp());
                g * sig * (1.0 + x * (1.0 - sig))
            })
            .collect();
        vec![Tensor::from_vec(grad_input, input.shape().to_vec()).expect("silu backward")]
    }
}

impl StdLayer {
    fn forward_dropout(d: &DropoutLocal, input: &Tensor) -> MlResult<Tensor> {
    if !d.training.load(Ordering::Relaxed) || d.p == 0.0 {
        return Ok(input.clone());
    }
    let scale = 1.0 / (1.0 - d.p);
    let mut rng = rand::thread_rng();
    let mask_data: Vec<f32> = (0..input.numel())
        .map(|_| if rng.r#gen::<f32>() >= d.p { scale } else { 0.0 })
        .collect();
    let mask = Tensor::from_vec(mask_data, input.shape().to_vec()).map_err(MlError::TensorError)?;
    let output = input.mul_raw(&mask)?;
    if tape::is_recording() {
        tape::record_op(TapeEntry {
            backward_op: Box::new(DropoutBackward),
            output_id: output.id(),
            input_ids: vec![input.id()],
            saved_tensors: vec![mask],
        });
    }
        Ok(output)
    }
}

pub(crate) struct DropoutBackward;
impl BackwardOp for DropoutBackward {
    fn name(&self) -> &str {
        "DropoutBackward"
    }
    fn backward(&self, grad_output: &Tensor, saved: &[Tensor]) -> Vec<Tensor> {
        vec![grad_output.mul_raw(&saved[0]).expect("dropout backward")]
    }
}

impl StdLayer {
    fn forward_lora_linear(l: &LoraLinearLocal, input: &Tensor) -> MlResult<Tensor> {
    let weight_t = l.base_weight.transpose_raw(-1, -2)?;
    let mut base_out = input.matmul_raw(&weight_t)?;
    if let Some(ref bias) = l.base_bias {
        base_out = base_out.add_raw(bias)?;
    }
        let lora_input = match &l.dropout {
            Some(d) if l.training.load(Ordering::Relaxed) => Self::forward_dropout(d, input)?,
            _ => input.clone(),
        };
    let h = lora_input.matmul_raw(&l.lora_a)?;
    let lora_out = h.matmul_raw(&l.lora_b)?.mul_scalar_raw(l.scale);
    let output = base_out.add_raw(&lora_out)?;
    if tape::is_recording() {
        tape::record_op(TapeEntry {
            backward_op: Box::new(LoraLinearBackward {
                input_shape: lora_input.shape().to_vec(),
                lora_a_shape: l.lora_a.shape().to_vec(),
                lora_b_shape: l.lora_b.shape().to_vec(),
                scale: l.scale,
            }),
            output_id: output.id(),
            input_ids: vec![lora_input.id(), l.lora_a.id(), l.lora_b.id()],
            saved_tensors: vec![
                lora_input,
                l.base_weight.clone(),
                l.lora_a.clone(),
                l.lora_b.clone(),
            ],
        });
    }
        Ok(output)
    }
}

pub(crate) struct LoraLinearBackward {
    input_shape: Vec<usize>,
    lora_a_shape: Vec<usize>,
    lora_b_shape: Vec<usize>,
    scale: f32,
}

impl BackwardOp for LoraLinearBackward {
    fn name(&self) -> &str {
        "LoraLinearBackward"
    }
    fn backward(&self, grad_output: &Tensor, saved: &[Tensor]) -> Vec<Tensor> {
        let lora_input = &saved[0];
        let base_weight = &saved[1];
        let lora_a = &saved[2];
        let lora_b = &saved[3];
        let lora_b_t = lora_b.transpose_raw(-1, -2).expect("lora_b^T");
        let lora_a_t = lora_a.transpose_raw(-1, -2).expect("lora_a^T");
        let grad_base = grad_output.matmul_raw(base_weight).expect("grad base");
        let grad_through_b = grad_output.matmul_raw(&lora_b_t).expect("grad @ lora_b^T");
        let grad_lora_path = grad_through_b
            .matmul_raw(&lora_a_t)
            .expect("grad lora path")
            .mul_scalar_raw(self.scale);
        let grad_input =
            unbroadcast(&grad_base.add_raw(&grad_lora_path).expect("grad add"), &self.input_shape);
        let h = lora_input.matmul_raw(lora_a).expect("h");
        let grad_lora_b = unbroadcast(
            &h.transpose_raw(-1, -2)
                .expect("h^T")
                .matmul_raw(grad_output)
                .expect("grad_lora_b")
                .mul_scalar_raw(self.scale),
            &self.lora_b_shape,
        );
        let grad_lora_a = unbroadcast(
            &lora_input
                .transpose_raw(-1, -2)
                .expect("lora_input^T")
                .matmul_raw(&grad_through_b)
                .expect("grad_lora_a")
                .mul_scalar_raw(self.scale),
            &self.lora_a_shape,
        );
        vec![grad_input, grad_lora_a, grad_lora_b]
    }
}

impl StdLayer {
    fn forward_layer_norm(ln: &LayerNormLocal, input: &Tensor) -> MlResult<Tensor> {
    let shape = input.shape().to_vec();
    let last_dim = shape[shape.len() - 1];
    let norm_size: usize = ln.normalized_shape.iter().product();
    assert_eq!(last_dim, norm_size, "LayerNorm: last dim mismatch");
    let data = input.to_vec();
    let gamma = ln.gamma.to_vec();
    let beta = ln.beta.to_vec();
    let n = data.len() / last_dim;
    let d = last_dim as f32;
    let mut normalized_data = vec![0.0f32; data.len()];
    let mut output_data = vec![0.0f32; data.len()];
    for i in 0..n {
        let start = i * last_dim;
        let row = &data[start..start + last_dim];
        let mean: f32 = row.iter().sum::<f32>() / d;
        let var: f32 = row.iter().map(|&x| (x - mean) * (x - mean)).sum::<f32>() / d;
        let inv_std = 1.0 / (var + ln.eps).sqrt();
        for j in 0..last_dim {
            let norm_val = (row[j] - mean) * inv_std;
            normalized_data[start + j] = norm_val;
            output_data[start + j] = gamma[j] * norm_val + beta[j];
        }
    }
    let output = Tensor::from_vec(output_data, shape.clone()).map_err(MlError::TensorError)?;
    let normalized = Tensor::from_vec(normalized_data, shape).map_err(MlError::TensorError)?;
    if tape::is_recording() {
        tape::record_op(TapeEntry {
            backward_op: Box::new(LayerNormBackward {
                eps: ln.eps,
                last_dim,
            }),
            output_id: output.id(),
            input_ids: vec![input.id(), ln.gamma.id(), ln.beta.id()],
            saved_tensors: vec![input.clone(), normalized, ln.gamma.clone()],
        });
    }
        Ok(output)
    }
}

pub(crate) struct LayerNormBackward {
    eps: f32,
    last_dim: usize,
}

impl BackwardOp for LayerNormBackward {
    fn name(&self) -> &str {
        "LayerNormBackward"
    }
    fn backward(&self, grad_output: &Tensor, saved: &[Tensor]) -> Vec<Tensor> {
        let (input, x_hat, gamma) = (&saved[0], &saved[1], &saved[2]);
        let (grad_data, input_data, x_hat_data, gamma_data) =
            (grad_output.to_vec(), input.to_vec(), x_hat.to_vec(), gamma.to_vec());
        let last_dim = self.last_dim;
        let d = last_dim as f32;
        let n = input_data.len() / last_dim;
        let mut grad_input_data = vec![0.0f32; input_data.len()];
        let mut grad_gamma_data = vec![0.0f32; last_dim];
        let mut grad_beta_data = vec![0.0f32; last_dim];
        for i in 0..n {
            let start = i * last_dim;
            for j in 0..last_dim {
                grad_gamma_data[j] += grad_data[start + j] * x_hat_data[start + j];
                grad_beta_data[j] += grad_data[start + j];
            }
        }
        for i in 0..n {
            let start = i * last_dim;
            let row = &input_data[start..start + last_dim];
            let mean: f32 = row.iter().sum::<f32>() / d;
            let var: f32 = row.iter().map(|&x| (x - mean) * (x - mean)).sum::<f32>() / d;
            let inv_std = 1.0 / (var + self.eps).sqrt();
            let dx_hat: Vec<f32> = (0..last_dim).map(|j| grad_data[start + j] * gamma_data[j]).collect();
            let sum_dx_hat: f32 = dx_hat.iter().sum();
            let sum_dx_hat_x_hat: f32 =
                (0..last_dim).map(|j| dx_hat[j] * x_hat_data[start + j]).sum();
            for j in 0..last_dim {
                grad_input_data[start + j] = inv_std / d
                    * (d * dx_hat[j] - sum_dx_hat - x_hat_data[start + j] * sum_dx_hat_x_hat);
            }
        }
        vec![
            Tensor::from_vec(grad_input_data, input.shape().to_vec()).expect("ln grad_input"),
            Tensor::from_vec(grad_gamma_data, vec![last_dim]).expect("ln grad_gamma"),
            Tensor::from_vec(grad_beta_data, vec![last_dim]).expect("ln grad_beta"),
        ]
    }
}

impl StdLayer {
    fn forward_batch_norm1d(bn: &BatchNorm1dLocal, input: &Tensor) -> MlResult<Tensor> {
    let shape = input.shape().to_vec();
    let ndim = shape.len();
    assert!(ndim == 2 || ndim == 3, "BatchNorm1d: expected 2D or 3D input");
    let (batch_size, channels) = (shape[0], shape[1]);
    assert_eq!(channels, bn.num_features, "BatchNorm1d: feature mismatch");
    let spatial_size = if ndim == 3 { shape[2] } else { 1 };
    let count_f = (batch_size * spatial_size) as f32;
    let data = input.to_vec();
    let gamma_data = bn.gamma.to_vec();
    let beta_data = bn.beta.to_vec();
    let mut output_data = vec![0.0f32; data.len()];
    let mut x_hat_data = vec![0.0f32; data.len()];
    let mut batch_mean = vec![0.0f32; channels];
    let mut batch_var_eps = vec![0.0f32; channels];
    let mut guard = bn.state.lock().unwrap_or_else(|e| e.into_inner());
    if guard.training {
        let mut batch_var = vec![0.0f32; channels];
        for c in 0..channels {
            let mut sum = 0.0f32;
            for b in 0..batch_size {
                for s in 0..spatial_size {
                    sum += data[b * channels * spatial_size + c * spatial_size + s];
                }
            }
            batch_mean[c] = sum / count_f;
            let mut sum_sq = 0.0f32;
            for b in 0..batch_size {
                for s in 0..spatial_size {
                    let diff = data[b * channels * spatial_size + c * spatial_size + s] - batch_mean[c];
                    sum_sq += diff * diff;
                }
            }
            batch_var[c] = sum_sq / count_f;
            batch_var_eps[c] = batch_var[c] + bn.eps;
            guard.running_mean[c] = (1.0 - bn.momentum) * guard.running_mean[c] + bn.momentum * batch_mean[c];
            guard.running_var[c] = (1.0 - bn.momentum) * guard.running_var[c] + bn.momentum * batch_var[c];
        }
    } else {
        for c in 0..channels {
            batch_mean[c] = guard.running_mean[c];
            batch_var_eps[c] = guard.running_var[c] + bn.eps;
        }
    }
    drop(guard);
    for c in 0..channels {
        let inv_std = 1.0 / batch_var_eps[c].sqrt();
        for b in 0..batch_size {
            for s in 0..spatial_size {
                let idx = b * channels * spatial_size + c * spatial_size + s;
                let norm_val = (data[idx] - batch_mean[c]) * inv_std;
                x_hat_data[idx] = norm_val;
                output_data[idx] = gamma_data[c] * norm_val + beta_data[c];
            }
        }
    }
    let output = Tensor::from_vec(output_data, shape.clone()).map_err(MlError::TensorError)?;
    let x_hat = Tensor::from_vec(x_hat_data, shape).map_err(MlError::TensorError)?;
    if tape::is_recording() {
        tape::record_op(TapeEntry {
            backward_op: Box::new(BatchNorm1dBackward {
                num_features: bn.num_features,
                batch_var_eps,
                batch_size,
                spatial_size,
            }),
            output_id: output.id(),
            input_ids: vec![input.id(), bn.gamma.id(), bn.beta.id()],
            saved_tensors: vec![input.clone(), x_hat, bn.gamma.clone()],
        });
    }
        Ok(output)
    }
}

pub(crate) struct BatchNorm1dBackward {
    num_features: usize,
    batch_var_eps: Vec<f32>,
    batch_size: usize,
    spatial_size: usize,
}

impl BackwardOp for BatchNorm1dBackward {
    fn name(&self) -> &str {
        "BatchNorm1dBackward"
    }
    fn backward(&self, grad_output: &Tensor, saved: &[Tensor]) -> Vec<Tensor> {
        let (input, x_hat, gamma) = (&saved[0], &saved[1], &saved[2]);
        let (grad_data, x_hat_data, gamma_data) =
            (grad_output.to_vec(), x_hat.to_vec(), gamma.to_vec());
        let (channels, batch_size, spatial_size) =
            (self.num_features, self.batch_size, self.spatial_size);
        let count_f = (batch_size * spatial_size) as f32;
        let mut grad_input_data = vec![0.0f32; grad_data.len()];
        let mut grad_gamma_data = vec![0.0f32; channels];
        let mut grad_beta_data = vec![0.0f32; channels];
        for c in 0..channels {
            let inv_std = 1.0 / self.batch_var_eps[c].sqrt();
            let g = gamma_data[c];
            let mut sum_dx_hat = 0.0f32;
            let mut sum_dx_hat_x_hat = 0.0f32;
            for b in 0..batch_size {
                for s in 0..spatial_size {
                    let idx = b * channels * spatial_size + c * spatial_size + s;
                    grad_beta_data[c] += grad_data[idx];
                    grad_gamma_data[c] += grad_data[idx] * x_hat_data[idx];
                    let dx_hat = grad_data[idx] * g;
                    sum_dx_hat += dx_hat;
                    sum_dx_hat_x_hat += dx_hat * x_hat_data[idx];
                }
            }
            for b in 0..batch_size {
                for s in 0..spatial_size {
                    let idx = b * channels * spatial_size + c * spatial_size + s;
                    let dx_hat = grad_data[idx] * g;
                    grad_input_data[idx] = inv_std / count_f
                        * (count_f * dx_hat - sum_dx_hat - x_hat_data[idx] * sum_dx_hat_x_hat);
                }
            }
        }
        vec![
            Tensor::from_vec(grad_input_data, input.shape().to_vec()).expect("bn grad_input"),
            Tensor::from_vec(grad_gamma_data, vec![channels]).expect("bn grad_gamma"),
            Tensor::from_vec(grad_beta_data, vec![channels]).expect("bn grad_beta"),
        ]
    }
}

impl StdLayer {
    fn forward_conv1d(c: &Conv1dLocal, input: &Tensor) -> MlResult<Tensor> {
    let input_shape = input.shape().to_vec();
    assert_eq!(input_shape.len(), 3, "Conv1d input must be 3-D");
    let (batch, in_ch, length) = (input_shape[0], input_shape[1], input_shape[2]);
    assert_eq!(in_ch, c.in_channels, "Conv1d: input channels mismatch");
    let out_length =
        (length + 2 * c.padding - c.dilation * (c.kernel_size - 1) - 1) / c.stride + 1;
    let (input_data, weight_data, bias_data) =
        (input.to_vec(), c.weight.to_vec(), c.bias.to_vec());
    let mut output_data = vec![0.0f32; batch * c.out_channels * out_length];
    for b in 0..batch {
        for oc in 0..c.out_channels {
            for o in 0..out_length {
                let mut sum = bias_data[oc];
                for ic in 0..c.in_channels {
                    for k in 0..c.kernel_size {
                        let input_pos =
                            (o * c.stride + k * c.dilation) as isize - c.padding as isize;
                        if input_pos >= 0 && (input_pos as usize) < length {
                            let input_idx = b * in_ch * length + ic * length + input_pos as usize;
                            let weight_idx =
                                oc * c.in_channels * c.kernel_size + ic * c.kernel_size + k;
                            sum += input_data[input_idx] * weight_data[weight_idx];
                        }
                    }
                }
                output_data[b * c.out_channels * out_length + oc * out_length + o] = sum;
            }
        }
    }
    let output = Tensor::from_vec(output_data, vec![batch, c.out_channels, out_length])
        .map_err(MlError::TensorError)?;
    if tape::is_recording() {
        tape::record_op(TapeEntry {
            backward_op: Box::new(Conv1dBackward {
                stride: c.stride,
                padding: c.padding,
                dilation: c.dilation,
                in_channels: c.in_channels,
                out_channels: c.out_channels,
                kernel_size: c.kernel_size,
                input_shape,
            }),
            output_id: output.id(),
            input_ids: vec![input.id(), c.weight.id(), c.bias.id()],
            saved_tensors: vec![input.clone(), c.weight.clone()],
        });
    }
        Ok(output)
    }
}

pub(crate) struct Conv1dBackward {
    stride: usize,
    padding: usize,
    dilation: usize,
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    input_shape: Vec<usize>,
}

impl BackwardOp for Conv1dBackward {
    fn name(&self) -> &str {
        "Conv1dBackward"
    }
    fn backward(&self, grad_output: &Tensor, saved: &[Tensor]) -> Vec<Tensor> {
        let (input, weight) = (&saved[0], &saved[1]);
        let (batch, in_ch, length) = (self.input_shape[0], self.input_shape[1], self.input_shape[2]);
        let out_length = grad_output.shape()[2];
        let (grad_data, input_data, weight_data) =
            (grad_output.to_vec(), input.to_vec(), weight.to_vec());
        let mut grad_bias_data = vec![0.0f32; self.out_channels];
        let mut grad_weight_data =
            vec![0.0f32; self.out_channels * self.in_channels * self.kernel_size];
        for b in 0..batch {
            for oc in 0..self.out_channels {
                for o in 0..out_length {
                    let g = grad_data[b * self.out_channels * out_length + oc * out_length + o];
                    grad_bias_data[oc] += g;
                    for ic in 0..self.in_channels {
                        for k in 0..self.kernel_size {
                            let input_pos = (o * self.stride + k * self.dilation) as isize
                                - self.padding as isize;
                            if input_pos >= 0 && (input_pos as usize) < length {
                                let input_idx = b * in_ch * length + ic * length + input_pos as usize;
                                let w_idx = oc * self.in_channels * self.kernel_size
                                    + ic * self.kernel_size
                                    + k;
                                grad_weight_data[w_idx] += g * input_data[input_idx];
                            }
                        }
                    }
                }
            }
        }
        let mut grad_input_data = vec![0.0f32; batch * in_ch * length];
        for b in 0..batch {
            for ic in 0..self.in_channels {
                for p in 0..length {
                    let mut sum = 0.0f32;
                    for oc in 0..self.out_channels {
                        for k in 0..self.kernel_size {
                            let num =
                                p as isize + self.padding as isize - (k * self.dilation) as isize;
                            if num >= 0 && num as usize % self.stride == 0 {
                                let o = num as usize / self.stride;
                                if o < out_length {
                                    let g_idx =
                                        b * self.out_channels * out_length + oc * out_length + o;
                                    let w_idx = oc * self.in_channels * self.kernel_size
                                        + ic * self.kernel_size
                                        + k;
                                    sum += grad_data[g_idx] * weight_data[w_idx];
                                }
                            }
                        }
                    }
                    grad_input_data[b * in_ch * length + ic * length + p] = sum;
                }
            }
        }
        vec![
            Tensor::from_vec(grad_input_data, self.input_shape.clone()).expect("conv grad_input"),
            Tensor::from_vec(
                grad_weight_data,
                vec![self.out_channels, self.in_channels, self.kernel_size],
            )
            .expect("conv grad_weight"),
            Tensor::from_vec(grad_bias_data, vec![self.out_channels]).expect("conv grad_bias"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::layer_local::BatchNorm1dState;
    use std::sync::atomic::AtomicBool;
    use std::sync::Mutex;

    fn make_linear(in_f: usize, out_f: usize) -> StdLayer {
        let mut weight = Tensor::randn([out_f, in_f]);
        weight.set_requires_grad(true);
        let mut bias = Tensor::zeros([out_f]);
        bias.set_requires_grad(true);
        StdLayer::Linear(LinearLocal { weight, bias })
    }

    #[test]
    fn test_all_layers_forward_and_params() {
        let x2 = Tensor::randn([2, 4]);
        let lin = make_linear(4, 3);
        assert_eq!(lin.parameters().len(), 2);
        assert_eq!(lin.forward(&ForwardLayerRequest::new(&x2)).expect("lin").output().shape(), &[2, 3]);

        let seq = StdLayer::Sequential(vec![make_linear(4, 3), StdLayer::Relu, StdLayer::Gelu, StdLayer::Silu, StdLayer::Sigmoid, StdLayer::Tanh]);
        assert_eq!(seq.forward(&ForwardLayerRequest::new(&x2)).expect("seq").output().shape(), &[2, 3]);

        let ln = StdLayer::LayerNorm(LayerNormLocal {
            gamma: Tensor::ones([4]),
            beta: Tensor::zeros([4]),
            normalized_shape: vec![4],
            eps: 1e-5,
        });
        assert_eq!(ln.forward(&ForwardLayerRequest::new(&x2)).expect("ln").output().shape(), &[2, 4]);

        let bn = StdLayer::BatchNorm1d(BatchNorm1dLocal {
            gamma: Tensor::ones([4]),
            beta: Tensor::zeros([4]),
            state: Mutex::new(BatchNorm1dState {
                running_mean: vec![0.0; 4],
                running_var: vec![1.0; 4],
                training: true,
            }),
            num_features: 4,
            eps: 1e-5,
            momentum: 0.1,
        });
        assert_eq!(bn.forward(&ForwardLayerRequest::new(&x2)).expect("bn").output().shape(), &[2, 4]);

        let drop = StdLayer::Dropout(DropoutLocal { p: 0.5, training: AtomicBool::new(false) });
        assert_eq!(drop.forward(&ForwardLayerRequest::new(&x2)).expect("drop").output().shape(), &[2, 4]);

        let conv = StdLayer::Conv1d(Conv1dLocal {
            weight: Tensor::randn([2, 3, 3]),
            bias: Tensor::zeros([2]),
            in_channels: 3,
            out_channels: 2,
            kernel_size: 3,
            stride: 1,
            padding: 0,
            dilation: 1,
        });
        let x3 = Tensor::randn([1, 3, 5]);
        assert_eq!(conv.forward(&ForwardLayerRequest::new(&x3)).expect("conv").output().shape(), &[1, 2, 3]);

        let lora = StdLayer::LoraLinear(LoraLinearLocal {
            base_weight: Tensor::randn([3, 4]),
            base_bias: Some(Tensor::zeros([3])),
            lora_a: Tensor::randn([4, 2]),
            lora_b: Tensor::zeros([2, 3]),
            scale: 1.0,
            dropout: None,
            training: AtomicBool::new(true),
        });
        assert_eq!(lora.forward(&ForwardLayerRequest::new(&x2)).expect("lora").output().shape(), &[2, 3]);
    }
}
