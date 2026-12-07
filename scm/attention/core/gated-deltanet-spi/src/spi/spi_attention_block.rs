use super::spi_activation::SpiActivation;
use super::spi_kv_cache_strategy::SpiKvCacheStrategy;
use super::spi_projection::SpiProjection;
use activation_api::{ActivateActivationRequest, Activation};
use attention_api::{
    AttentionBlock, AttentionError, StepAttentionBlockRequest, StepAttentionBlockResponse,
};
use mlautograd::Tensor;
use projection_api::{ProjectProjectionRequest, Projection};
use state_cache_api::{
    AttendKvCacheStrategyRequest, KvCacheStrategy, PushKvCacheStrategyRequest,
};
use std::sync::Mutex;

pub(crate) struct SpiAttentionBlock {
    pub(crate) q_proj: SpiProjection,
    pub(crate) k_proj: SpiProjection,
    pub(crate) v_proj: SpiProjection,
    pub(crate) gate_proj: SpiProjection,
    pub(crate) gate_act: SpiActivation,
    pub(crate) o_proj: SpiProjection,
    pub(crate) state: SpiKvCacheStrategy,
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
            SpiProjection { weight, bias }
        };
        Self {
            q_proj: mk_proj(),
            k_proj: mk_proj(),
            v_proj: mk_proj(),
            gate_proj: mk_proj(),
            gate_act: SpiActivation,
            o_proj: mk_proj(),
            state: SpiKvCacheStrategy {
                state: Mutex::new(vec![0.0; dim * dim]),
                dim,
                decay: 0.995,
            },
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
        let q = self
            .q_proj
            .project(&ProjectProjectionRequest::new(input))
            .map_err(|e| AttentionError::InvalidConfig(e.to_string()))?;
        let k = self
            .k_proj
            .project(&ProjectProjectionRequest::new(input))
            .map_err(|e| AttentionError::InvalidConfig(e.to_string()))?;
        let v = self
            .v_proj
            .project(&ProjectProjectionRequest::new(input))
            .map_err(|e| AttentionError::InvalidConfig(e.to_string()))?;
        let gate_pre = self
            .gate_proj
            .project(&ProjectProjectionRequest::new(input))
            .map_err(|e| AttentionError::InvalidConfig(e.to_string()))?;
        let gate = self
            .gate_act
            .activate(&ActivateActivationRequest::new(gate_pre.output()))
            .map_err(|e| AttentionError::InvalidConfig(e.to_string()))?;
        self.state
            .push(&PushKvCacheStrategyRequest::new(k.output(), v.output()))
            .map_err(|e| AttentionError::InvalidConfig(e.to_string()))?;
        let attn = self
            .state
            .attend(&AttendKvCacheStrategyRequest::new(q.output()))
            .map_err(|e| AttentionError::InvalidConfig(e.to_string()))?;
        let gated = attn
            .output()
            .mul_raw(gate.output())
            .map_err(|e| AttentionError::InvalidConfig(e.to_string()))?;
        let projected = self
            .o_proj
            .project(&ProjectProjectionRequest::new(&gated))
            .map_err(|e| AttentionError::InvalidConfig(e.to_string()))?;
        Ok(StepAttentionBlockResponse::new(projected.output().clone()))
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
        assert!(attn.state.is_constant_memory());
        assert_eq!(attn.state.state_bytes(), 64);
    }
}
