use super::attention_block_local::{Proj, RecurrentState};
use attention_api::{
    AttentionBlock, AttentionError, StepAttentionBlockRequest, StepAttentionBlockResponse,
};
use mlautograd::Tensor;
use std::sync::Mutex;

pub(crate) struct SpiAttentionBlock {
    pub(crate) q_proj: Proj,
    pub(crate) k_proj: Proj,
    pub(crate) v_proj: Proj,
    pub(crate) gate_proj: Proj,
    pub(crate) o_proj: Proj,
    pub(crate) state: Mutex<RecurrentState>,
}

impl Default for SpiAttentionBlock {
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
            gate_proj: mk_proj(),
            o_proj: mk_proj(),
            state: Mutex::new(RecurrentState {
                state: vec![0.0; dim * dim],
                dim,
                decay: 0.995,
            }),
        }
    }
}

impl AttentionBlock for SpiAttentionBlock {
    fn id(&self) -> &str {
        "gated_deltanet"
    }

    fn step(
        &self,
        request: &StepAttentionBlockRequest<'_>,
    ) -> Result<StepAttentionBlockResponse, AttentionError> {
        let input = request.input();
        let q = self.q_proj.forward(input)?;
        let k = self.k_proj.forward(input)?;
        let v = self.v_proj.forward(input)?;
        let gate_logits = self.gate_proj.forward(input)?;
        let gate = Tensor::new(gate_logits.inner().sigmoid(), false);
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let dim = guard.dim;
        let decay = guard.decay;
        let k_vec = k.to_vec();
        let v_vec = v.to_vec();
        let q_vec = q.to_vec();
        if k_vec.len() < dim || v_vec.len() < dim || q_vec.len() < dim {
            return Err(AttentionError::InvalidConfig(format!(
                "shape mismatch: expected [1, {dim}]"
            )));
        }
        if dim > 0 {
            let k_norm: f32 = k_vec[..dim].iter().map(|x| x * x).sum();
            let k_inv = if k_norm > 1e-12 { 1.0 / k_norm.sqrt() } else { 0.0 };
            let mut retrieved = vec![0.0_f32; dim];
            for i in 0..dim {
                let ki = k_vec[i] * k_inv;
                let row = &guard.state[i * dim..(i + 1) * dim];
                for j in 0..dim {
                    retrieved[j] += row[j] * ki;
                }
            }
            for i in 0..dim {
                let ki = k_vec[i] * k_inv;
                let row = &mut guard.state[i * dim..(i + 1) * dim];
                for j in 0..dim {
                    row[j] = decay * row[j] + ki * (v_vec[j] - retrieved[j]);
                }
            }
        }
        let mut out = vec![0.0_f32; dim];
        if dim > 0 {
            let q_norm: f32 = q_vec[..dim].iter().map(|x| x * x).sum();
            let q_inv = if q_norm > 1e-12 { 1.0 / q_norm.sqrt() } else { 0.0 };
            for i in 0..dim {
                let qi = q_vec[i] * q_inv;
                let row = &guard.state[i * dim..(i + 1) * dim];
                for j in 0..dim {
                    out[j] += row[j] * qi;
                }
            }
        }
        drop(guard);
        let attn = Tensor::from_vec(out, vec![1, dim])
            .map_err(|e| AttentionError::InvalidConfig(e.to_string()))?;
        let gated = attn
            .mul_raw(&gate)
            .map_err(|e| AttentionError::InvalidConfig(e.to_string()))?;
        let projected = self.o_proj.forward(&gated)?;
        Ok(StepAttentionBlockResponse::new(projected))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gated_deltanet_step_finite_and_constant_state() {
        let attn = SpiAttentionBlock::default();
        let x = Tensor::from_vec(vec![0.5, -0.5, 1.0, 0.25], vec![1, 4]).expect("x");
        let out = attn.step(&StepAttentionBlockRequest::new(&x)).expect("step");
        assert_eq!(out.output().shape(), &[1, 4]);
        assert!(out.output().to_vec().iter().all(|v| v.is_finite()));
        assert_eq!(attn.state.lock().unwrap().state.len(), 16);
    }
}
