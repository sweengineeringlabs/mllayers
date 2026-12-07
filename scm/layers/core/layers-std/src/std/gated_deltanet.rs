use super::linear::Linear;

/// Gated DeltaNet linear attention (`O(1)` recurrent state) layer with trainable projections.
pub struct GatedDeltaNet {
    pub(crate) n_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) q_proj: Linear,
    pub(crate) k_proj: Linear,
    pub(crate) v_proj: Linear,
    pub(crate) gate_proj: Linear,
    pub(crate) o_proj: Linear,
}

impl GatedDeltaNet {
    pub fn new(n_heads: usize, head_dim: usize) -> Self {
        let d_model = n_heads * head_dim;
        Self {
            n_heads,
            head_dim,
            q_proj: Linear::new(d_model, d_model),
            k_proj: Linear::new(d_model, d_model),
            v_proj: Linear::new(d_model, d_model),
            gate_proj: Linear::new(d_model, d_model),
            o_proj: Linear::new(d_model, d_model),
        }
    }

    pub fn n_heads(&self) -> usize {
        self.n_heads
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }
}

use mlautograd::{MlResult, Tensor};
use mllayers_api::attention::AttentionBlock;
use mllayers_api::state_cache::KvCacheStrategy;
use mllayers_api::Layer;
use super::sigmoid::Sigmoid;
use super::recurrent_fixed_state::RecurrentFixedState;

impl Layer for GatedDeltaNet {
    fn forward(&mut self, input: &Tensor) -> MlResult<Tensor> {
        let mut cache = RecurrentFixedState::new(self.n_heads * self.head_dim, 0.995);
        self.step(input, &mut cache)
    }

    fn parameters(&self) -> Vec<&Tensor> {
        let mut params = self.q_proj.parameters();
        params.extend(self.k_proj.parameters());
        params.extend(self.v_proj.parameters());
        params.extend(self.gate_proj.parameters());
        params.extend(self.o_proj.parameters());
        params
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut params = self.q_proj.parameters_mut();
        params.extend(self.k_proj.parameters_mut());
        params.extend(self.v_proj.parameters_mut());
        params.extend(self.gate_proj.parameters_mut());
        params.extend(self.o_proj.parameters_mut());
        params
    }
}

impl AttentionBlock for GatedDeltaNet {
    fn id(&self) -> &str {
        "gated_deltanet"
    }

    fn step(&mut self, input: &Tensor, cache: &mut dyn KvCacheStrategy) -> MlResult<Tensor> {
        let q = self.q_proj.forward(input)?;
        let k = self.k_proj.forward(input)?;
        let v = self.v_proj.forward(input)?;
        let gate_logits = self.gate_proj.forward(input)?;
        let gate = Sigmoid::new().forward(&gate_logits)?;
        cache.push(&k, &v)?;
        let attn = cache.attend(&q)?;
        let gated = attn.mul_raw(&gate)?;
        self.o_proj.forward(&gated)
    }
}