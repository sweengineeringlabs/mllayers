use super::positional_encoding_local::RopeBackward;
use mlautograd::{tape, TapeEntry, Tensor};
use positional_api::{
    EncodePositionalEncodingRequest, EncodePositionalEncodingResponse, PositionalEncoding,
    PositionalError,
};

#[derive(Default)]
pub(crate) struct StdPositionalEncoding;

impl PositionalEncoding for StdPositionalEncoding {
    fn id(&self) -> &str {
        "rope"
    }

    fn encode(
        &self,
        request: &EncodePositionalEncodingRequest<'_>,
    ) -> Result<EncodePositionalEncodingResponse, PositionalError> {
        let input = request.input();
        let shape = input.shape().to_vec();
        let dim = shape.last().copied().unwrap_or(0);
        if dim == 0 || !dim.is_multiple_of(2) || input.numel() == 0 {
            return Err(PositionalError::InvalidConfig(
                "rope requires non-empty tensor with even last dimension".to_owned(),
            ));
        }
        let data = input.to_vec();
        let rows = data.len() / dim;
        let mut out = vec![0.0_f32; data.len()];
        for pos in 0..rows {
            let start = pos * dim;
            for i in (0..dim).step_by(2) {
                let freq = 10000.0_f32.powf(-(i as f32) / (dim as f32));
                let theta = (pos as f32) * freq;
                let (sin_t, cos_t) = theta.sin_cos();
                let x0 = data[start + i];
                let x1 = data[start + i + 1];
                out[start + i] = x0 * cos_t - x1 * sin_t;
                out[start + i + 1] = x0 * sin_t + x1 * cos_t;
            }
        }
        let output = Tensor::from_vec(out, shape)
            .map_err(|e| PositionalError::InvalidConfig(e.to_string()))?;
        if tape::is_recording() {
            tape::record_op(TapeEntry {
                backward_op: Box::new(RopeBackward),
                output_id: output.id(),
                input_ids: vec![input.id()],
                saved_tensors: vec![input.clone()],
            });
        }
        Ok(EncodePositionalEncodingResponse::new(output))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rope_preserves_norm_and_pos0_identity() {
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0], vec![2, 4]).expect("x");
        let y = StdPositionalEncoding
            .encode(&EncodePositionalEncodingRequest::new(&x))
            .expect("rope")
            .output()
            .to_vec();
        // pos 0: theta = 0 -> identity
        assert!((y[0] - 1.0).abs() < 1e-6);
        assert!((y[1] - 2.0).abs() < 1e-6);
        // pos 1: rotation preserves L2 norm
        let norm_in: f32 = x.to_vec()[4..8].iter().map(|v| v * v).sum();
        let norm_out: f32 = y[4..8].iter().map(|v| v * v).sum();
        assert!((norm_in - norm_out).abs() < 1e-4);
    }
}
