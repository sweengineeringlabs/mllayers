use super::ffn_block_local::ExpertProj;
use ffn_api::{FfnBlock, FfnError, ForwardFfnBlockRequest, ForwardFfnBlockResponse};
use mlautograd::Tensor;

pub(crate) struct SpiFfnBlock {
    pub(crate) router: Tensor,
    pub(crate) experts: Vec<ExpertProj>,
    pub(crate) top_k: usize,
}

impl Default for SpiFfnBlock {
    fn default() -> Self {
        let (d_model, d_ff, n_experts) = (4, 8, 4);
        let mut router = Tensor::randn([n_experts, d_model]).mul_scalar_raw(0.1);
        router.set_requires_grad(true);
        let experts = (0..n_experts)
            .map(|_| {
                let mut w1 = Tensor::randn([d_ff, d_model]).mul_scalar_raw(0.2);
                w1.set_requires_grad(true);
                let mut w2 = Tensor::randn([d_model, d_ff]).mul_scalar_raw(0.2);
                w2.set_requires_grad(true);
                ExpertProj { w1, w2 }
            })
            .collect();
        Self {
            router,
            experts,
            top_k: 2,
        }
    }
}

impl FfnBlock for SpiFfnBlock {
    fn id(&self) -> &str {
        "moe_top2"
    }

    fn forward(
        &self,
        request: &ForwardFfnBlockRequest<'_>,
    ) -> Result<ForwardFfnBlockResponse, FfnError> {
        let input = request.input();
        if input.numel() == 0 {
            return Err(FfnError::InvalidConfig("moe input must be non-empty".to_owned()));
        }
        let rt = self
            .router
            .transpose_raw(-1, -2)
            .map_err(|e| FfnError::InvalidConfig(e.to_string()))?;
        let logits = input
            .matmul_raw(&rt)
            .map_err(|e| FfnError::InvalidConfig(e.to_string()))?
            .to_vec();
        let n_exp = self.experts.len();
        let mut indexed: Vec<(usize, f32)> = logits.iter().copied().take(n_exp).enumerate().collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top = &indexed[..self.top_k.min(n_exp)];
        let max_l = top.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = top.iter().map(|x| (x.1 - max_l).exp()).collect();
        let sum_e: f32 = exps.iter().sum();
        let mut acc = vec![0.0_f32; input.numel()];
        for ((idx, _), e_w) in top.iter().zip(exps.iter()) {
            let w = e_w / sum_e.max(1e-12);
            let exp_out = self.experts[*idx].forward(input)?.to_vec();
            for (a, v) in acc.iter_mut().zip(exp_out.iter()) {
                *a += w * v;
            }
        }
        let out = Tensor::from_vec(acc, input.shape().to_vec())
            .map_err(|e| FfnError::InvalidConfig(e.to_string()))?;
        Ok(ForwardFfnBlockResponse::new(out))
    }

    fn parameters(&self) -> Vec<&Tensor> {
        let mut params = vec![&self.router];
        for e in &self.experts {
            params.push(&e.w1);
            params.push(&e.w2);
        }
        params
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_moe_top2_forward_shape_and_params() {
        let moe = SpiFfnBlock::default();
        assert_eq!(moe.parameters().len(), 9);
        let x = Tensor::from_vec(vec![0.5, -0.5, 1.0, 0.25], vec![1, 4]).expect("x");
        let y = moe.forward(&ForwardFfnBlockRequest::new(&x)).expect("moe");
        assert_eq!(y.output().shape(), &[1, 4]);
        assert!(y.output().to_vec().iter().all(|v| v.is_finite()));
    }
}
