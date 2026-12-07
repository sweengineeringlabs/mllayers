use super::ffn_block_local::FfnProj;
use ffn_api::{FfnBlock, FfnError, ForwardFfnBlockRequest, ForwardFfnBlockResponse};
use mlautograd::Tensor;

pub(crate) struct StdFfnBlock {
    pub(crate) gate_proj: FfnProj,
    pub(crate) up_proj: FfnProj,
    pub(crate) down_proj: FfnProj,
}

impl Default for StdFfnBlock {
    fn default() -> Self {
        let (d_model, d_ff) = (4, 8);
        let mk = |out_d: usize, in_d: usize| {
            let scale = (6.0_f32 / (in_d + out_d) as f32).sqrt();
            let mut weight = Tensor::randn([out_d, in_d]).mul_scalar_raw(scale);
            weight.set_requires_grad(true);
            FfnProj { weight }
        };
        Self {
            gate_proj: mk(d_ff, d_model),
            up_proj: mk(d_ff, d_model),
            down_proj: mk(d_model, d_ff),
        }
    }
}

impl FfnBlock for StdFfnBlock {
    fn id(&self) -> &str {
        "swiglu"
    }

    fn forward(
        &self,
        request: &ForwardFfnBlockRequest<'_>,
    ) -> Result<ForwardFfnBlockResponse, FfnError> {
        let input = request.input();
        if input.numel() == 0 {
            return Err(FfnError::InvalidConfig("swiglu input must be non-empty".to_owned()));
        }
        let gate = self.gate_proj.forward(input)?;
        let gate_act = Tensor::from_vec(
            gate.to_vec()
                .into_iter()
                .map(|x| x * (1.0 / (1.0 + (-x).exp())))
                .collect(),
            gate.shape().to_vec(),
        )
        .map_err(|e| FfnError::InvalidConfig(e.to_string()))?;
        let up = self.up_proj.forward(input)?;
        let hidden = gate_act
            .mul_raw(&up)
            .map_err(|e| FfnError::InvalidConfig(e.to_string()))?;
        let out = self.down_proj.forward(&hidden)?;
        Ok(ForwardFfnBlockResponse::new(out))
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![
            &self.gate_proj.weight,
            &self.up_proj.weight,
            &self.down_proj.weight,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_swiglu_forward_shape_and_params() {
        let ffn = StdFfnBlock::default();
        assert_eq!(ffn.parameters().len(), 3);
        let x = Tensor::from_vec(vec![0.5, -0.5, 1.0, 0.25], vec![1, 4]).expect("x");
        let y = ffn.forward(&ForwardFfnBlockRequest::new(&x)).expect("swiglu");
        assert_eq!(y.output().shape(), &[1, 4]);
        assert!(y.output().to_vec().iter().all(|v| v.is_finite()));
    }
}
