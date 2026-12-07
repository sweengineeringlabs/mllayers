use mlautograd::{MlResult, Tensor};
use crate::api::traits::attention_block::AttentionBlock;
use crate::api::traits::kv_cache_strategy::KvCacheStrategy;
use crate::api::traits::layer::Layer;
use crate::api::types::activations::Sigmoid;
use crate::api::types::gated_deltanet::GatedDeltaNet;
use crate::api::types::recurrent_fixed_state::RecurrentFixedState;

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
