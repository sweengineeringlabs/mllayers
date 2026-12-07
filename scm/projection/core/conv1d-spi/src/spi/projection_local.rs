use mlautograd::{BackwardOp, Tensor};

pub(crate) struct Conv1dBackward {
    pub(crate) stride: usize,
    pub(crate) padding: usize,
    pub(crate) dilation: usize,
    pub(crate) in_channels: usize,
    pub(crate) out_channels: usize,
    pub(crate) kernel_size: usize,
    pub(crate) input_shape: Vec<usize>,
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
            Tensor::from_vec(grad_input_data, self.input_shape.clone())
                .unwrap_or_else(|_| Tensor::zeros(self.input_shape.as_slice())),
            Tensor::from_vec(
                grad_weight_data,
                vec![self.out_channels, self.in_channels, self.kernel_size],
            )
            .unwrap_or_else(|_| Tensor::zeros([self.out_channels, self.in_channels, self.kernel_size])),
            Tensor::from_vec(grad_bias_data, vec![self.out_channels])
                .unwrap_or_else(|_| Tensor::zeros([self.out_channels])),
        ]
    }
}
