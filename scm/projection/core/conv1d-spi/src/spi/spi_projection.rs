use super::projection_local::Conv1dBackward;
use mlautograd::{tape, TapeEntry, Tensor};
use projection_api::{
    ProjectProjectionRequest, ProjectProjectionResponse, Projection, ProjectionError,
};

pub(crate) struct SpiProjection {
    pub(crate) weight: Tensor,
    pub(crate) bias: Tensor,
    pub(crate) in_channels: usize,
    pub(crate) out_channels: usize,
    pub(crate) kernel_size: usize,
    pub(crate) stride: usize,
    pub(crate) padding: usize,
    pub(crate) dilation: usize,
}

impl Default for SpiProjection {
    fn default() -> Self {
        let (in_channels, out_channels, kernel_size) = (4, 4, 3);
        let fan_in = in_channels * kernel_size;
        let fan_out = out_channels * kernel_size;
        let scale = (6.0_f32 / (fan_in + fan_out) as f32).sqrt();
        let mut weight =
            Tensor::randn([out_channels, in_channels, kernel_size]).mul_scalar_raw(scale);
        weight.set_requires_grad(true);
        let mut bias = Tensor::zeros([out_channels]);
        bias.set_requires_grad(true);
        Self {
            weight,
            bias,
            in_channels,
            out_channels,
            kernel_size,
            stride: 1,
            padding: 0,
            dilation: 1,
        }
    }
}

impl Projection for SpiProjection {
    fn id(&self) -> &str {
        "conv1d"
    }

    fn project(
        &self,
        request: &ProjectProjectionRequest<'_>,
    ) -> Result<ProjectProjectionResponse, ProjectionError> {
        let input = request.input();
        let input_shape = input.shape().to_vec();
        if input_shape.len() != 3 {
            return Err(ProjectionError::InvalidConfig(
                "Conv1d input must be 3-D".to_owned(),
            ));
        }
        let (batch, in_ch, length) = (input_shape[0], input_shape[1], input_shape[2]);
        if in_ch != self.in_channels {
            return Err(ProjectionError::InvalidConfig(format!(
                "Conv1d: expected {} channels, got {in_ch}",
                self.in_channels
            )));
        }
        let out_length =
            (length + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1)
                / self.stride
                + 1;
        let (input_data, weight_data, bias_data) =
            (input.to_vec(), self.weight.to_vec(), self.bias.to_vec());
        let mut output_data = vec![0.0f32; batch * self.out_channels * out_length];
        for b in 0..batch {
            for oc in 0..self.out_channels {
                for o in 0..out_length {
                    let mut sum = bias_data[oc];
                    for ic in 0..self.in_channels {
                        for k in 0..self.kernel_size {
                            let input_pos =
                                (o * self.stride + k * self.dilation) as isize - self.padding as isize;
                            if input_pos >= 0 && (input_pos as usize) < length {
                                let input_idx = b * in_ch * length + ic * length + input_pos as usize;
                                let weight_idx =
                                    oc * self.in_channels * self.kernel_size + ic * self.kernel_size + k;
                                sum += input_data[input_idx] * weight_data[weight_idx];
                            }
                        }
                    }
                    output_data[b * self.out_channels * out_length + oc * out_length + o] = sum;
                }
            }
        }
        let output = Tensor::from_vec(output_data, vec![batch, self.out_channels, out_length])
            .map_err(|e| ProjectionError::InvalidConfig(e.to_string()))?;
        if tape::is_recording() {
            tape::record_op(TapeEntry {
                backward_op: Box::new(Conv1dBackward {
                    stride: self.stride,
                    padding: self.padding,
                    dilation: self.dilation,
                    in_channels: self.in_channels,
                    out_channels: self.out_channels,
                    kernel_size: self.kernel_size,
                    input_shape,
                }),
                output_id: output.id(),
                input_ids: vec![input.id(), self.weight.id(), self.bias.id()],
                saved_tensors: vec![input.clone(), self.weight.clone()],
            });
        }
        Ok(ProjectProjectionResponse::new(output))
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![&self.weight, &self.bias]
    }
}
