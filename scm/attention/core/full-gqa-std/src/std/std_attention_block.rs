use super::attention_block_local::{KvState, Proj};
use attention_api::{
    AttentionBlock, AttentionError, StepAttentionBlockRequest, StepAttentionBlockResponse,
};
use mlautograd::Tensor;
use std::sync::Mutex;

pub(crate) struct StdAttentionBlock {
    pub(crate) q_proj: Proj,
    pub(crate) k_proj: Proj,
    pub(crate) v_proj: Proj,
    pub(crate) o_proj: Proj,
    pub(crate) cache: Mutex<KvState>,
}

impl Default for StdAttentionBlock {
    fn default() -> Self {
        let dim = 4;
        let mk_proj = || {
            let scale = (6.0_f32 / (dim * 2) as f32).sqrt();
            let mut weight = Tensor::randn([dim, dim]).mul_scalar_raw(scale);
            weight.set_requires_grad(true);
            let mut bias = Tensor::zeros([dim]);
            bias.set_requires_grad(true);
            Proj { weight, bias }
        };
        Self {
            q_proj: mk_proj(),
            k_proj: mk_proj(),
            v_proj: mk_proj(),
            o_proj: mk_proj(),
            cache: Mutex::new(KvState {
                keys: Vec::new(),
                vals: Vec::new(),
                dim,
            }),
        }
    }
}

impl AttentionBlock for StdAttentionBlock {
    fn id(&self) -> &str {
        "full_gqa"
    }

    fn step(
        &self,
        request: &StepAttentionBlockRequest<'_>,
    ) -> Result<StepAttentionBlockResponse, AttentionError> {
        let input = request.input();
        let q = self.q_proj.forward(input)?;
        let k = self.k_proj.forward(input)?;
        let v = self.v_proj.forward(input)?;
        let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let dim = guard.dim;
        let k_vec = k.to_vec();
        let v_vec = v.to_vec();
        let q_vec = q.to_vec();
        if k_vec.len() < dim || v_vec.len() < dim || q_vec.len() < dim {
            return Err(AttentionError::InvalidConfig(format!(
                "shape mismatch: expected [1, {dim}]"
            )));
        }
        guard.keys.push(k_vec[..dim].to_vec());
        guard.vals.push(v_vec[..dim].to_vec());
        let scale = 1.0 / (dim.max(1) as f32).sqrt();
        let mut scores = Vec::with_capacity(guard.keys.len());
        let mut max_score = f32::NEG_INFINITY;
        for key in &guard.keys {
            let dot: f32 = q_vec[..dim].iter().zip(key.iter()).map(|(a, b)| a * b).sum();
            let s = dot * scale;
            if s > max_score {
                max_score = s;
            }
            scores.push(s);
        }
        let mut sum_exp = 0.0_f32;
        for s in &mut scores {
            *s = (*s - max_score).exp();
            sum_exp += *s;
        }
        let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
        let mut out = vec![0.0_f32; dim];
        for (w, val) in scores.iter().zip(guard.vals.iter()) {
            let weight = w * inv_sum;
            for j in 0..dim {
                out[j] += weight * val[j];
            }
        }
        drop(guard);
        let attn = Tensor::from_vec(out, vec![1, dim])
            .map_err(|e| AttentionError::InvalidConfig(e.to_string()))?;
        let projected = self.o_proj.forward(&attn)?;
        Ok(StepAttentionBlockResponse::new(projected))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_full_gqa_step_and_cache_growth() {
        let attn = StdAttentionBlock::default();
        let x = Tensor::from_vec(vec![0.5, -0.5, 1.0, 0.25], vec![1, 4]).expect("x");
        let out1 = attn.step(&StepAttentionBlockRequest::new(&x)).expect("step1");
        assert_eq!(out1.output().shape(), &[1, 4]);
        assert!(out1.output().to_vec().iter().all(|v| v.is_finite()));
        let out2 = attn.step(&StepAttentionBlockRequest::new(&x)).expect("step2");
        assert_eq!(out2.output().shape(), &[1, 4]);
        assert_eq!(attn.cache.lock().unwrap().keys.len(), 2);
    }
}
