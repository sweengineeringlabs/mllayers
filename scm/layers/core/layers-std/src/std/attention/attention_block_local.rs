use super::super::layer_local::LinearLocal;
use super::super::state_cache::StdKvCacheStrategy;
use mlautograd::Tensor;
use mllayer_api::attention::AttentionError;
use mllayer_api::state_cache::{
    AttendKvCacheStrategyRequest, KvCacheStrategy, PushKvCacheStrategyRequest,
};

pub(crate) struct FullGqaAttention {
    pub(crate) q_proj: LinearLocal,
    pub(crate) k_proj: LinearLocal,
    pub(crate) v_proj: LinearLocal,
    pub(crate) o_proj: LinearLocal,
    pub(crate) cache: StdKvCacheStrategy,
}

impl FullGqaAttention {
    pub(crate) fn step(&self, input: &Tensor) -> Result<Tensor, AttentionError> {
        let map = |e: mlautograd::MlError| AttentionError::InvalidConfig(e.to_string());
        let q = self.q_proj.forward(input).map_err(map)?;
        let k = self.k_proj.forward(input).map_err(map)?;
        let v = self.v_proj.forward(input).map_err(map)?;
        self.cache
            .push(&PushKvCacheStrategyRequest::new(&k, &v))
            .map_err(|e| AttentionError::InvalidConfig(e.to_string()))?;
        let attn = self
            .cache
            .attend(&AttendKvCacheStrategyRequest::new(&q))
            .map_err(|e| AttentionError::InvalidConfig(e.to_string()))?;
        self.o_proj.forward(attn.output()).map_err(map)
    }
}

pub(crate) struct GatedDeltaNet {
    pub(crate) q_proj: LinearLocal,
    pub(crate) k_proj: LinearLocal,
    pub(crate) v_proj: LinearLocal,
    pub(crate) gate_proj: LinearLocal,
    pub(crate) o_proj: LinearLocal,
    pub(crate) cache: StdKvCacheStrategy,
}

impl GatedDeltaNet {
    pub(crate) fn step(&self, input: &Tensor) -> Result<Tensor, AttentionError> {
        let map = |e: mlautograd::MlError| AttentionError::InvalidConfig(e.to_string());
        let q = self.q_proj.forward(input).map_err(map)?;
        let k = self.k_proj.forward(input).map_err(map)?;
        let v = self.v_proj.forward(input).map_err(map)?;
        let gate_logits = self.gate_proj.forward(input).map_err(map)?;
        let gate = Tensor::new(gate_logits.inner().sigmoid(), false);
        self.cache
            .push(&PushKvCacheStrategyRequest::new(&k, &v))
            .map_err(|e| AttentionError::InvalidConfig(e.to_string()))?;
        let attn = self
            .cache
            .attend(&AttendKvCacheStrategyRequest::new(&q))
            .map_err(|e| AttentionError::InvalidConfig(e.to_string()))?;
        let gated = attn
            .output()
            .mul_raw(&gate)
            .map_err(|e| AttentionError::InvalidConfig(e.to_string()))?;
        self.o_proj.forward(&gated).map_err(map)
    }
}
