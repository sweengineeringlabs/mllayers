use super::positional_encoding_local::AlibiBackward;
use mlautograd::{tape, TapeEntry, Tensor};
use positional_api::{
    EncodePositionalEncodingRequest, EncodePositionalEncodingResponse, PositionalEncoding,
    PositionalError,
};

#[derive(Default)]
pub(crate) struct SpiPositionalEncoding;

impl PositionalEncoding for SpiPositionalEncoding {
    fn id(&self) -> &str {
        "alibi"
    }

    fn encode(
        &self,
        request: &EncodePositionalEncodingRequest<'_>,
    ) -> Result<EncodePositionalEncodingResponse, PositionalError> {
        let input = request.input();
        let shape = input.shape().to_vec();
        let cols = shape.last().copied().unwrap_or(0);
        if cols == 0 || input.numel() == 0 {
            return Err(PositionalError::InvalidConfig(
                "alibi requires non-empty tensor".to_owned(),
            ));
        }
        let data = input.to_vec();
        let rows = data.len() / cols;
        let slope = 0.5_f32;
        let mut out = vec![0.0_f32; data.len()];
        for i in 0..rows {
            for j in 0..cols {
                let dist = i.abs_diff(j) as f32;
                out[i * cols + j] = data[i * cols + j] - slope * dist;
            }
        }
        let output = Tensor::from_vec(out, shape)
            .map_err(|e| PositionalError::InvalidConfig(e.to_string()))?;
        if tape::is_recording() {
            tape::record_op(TapeEntry {
                backward_op: Box::new(AlibiBackward),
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
    fn test_alibi_diagonal_unchanged_and_distance_penalty() {
        let x = Tensor::zeros([2, 2]);
        let y = SpiPositionalEncoding
            .encode(&EncodePositionalEncodingRequest::new(&x))
            .expect("alibi")
            .output()
            .to_vec();
        assert!((y[0] - 0.0).abs() < 1e-6);
        assert!((y[1] - (-0.5)).abs() < 1e-6);
        assert!((y[2] - (-0.5)).abs() < 1e-6);
        assert!((y[3] - 0.0).abs() < 1e-6);
    }
}
