use mlautograd::{MlResult, Tensor};
use crate::api::traits::attention_block::AttentionBlock;
use crate::api::traits::kv_cache_strategy::KvCacheStrategy;
use crate::api::traits::layer::Layer;
use crate::api::types::full_gqa_attention::FullGqaAttention;
use crate::api::types::standard_kv_cache::StandardKvCache;

impl Layer for FullGqaAttention {
    fn forward(&mut self, input: &Tensor) -> MlResult<Tensor> {
        let mut cache = StandardKvCache::new(self.n_heads * self.head_dim);
        self.step(input, &mut cache)
    }

    fn parameters(&self) -> Vec<&Tensor> {
        let mut params = self.q_proj.parameters();
        params.extend(self.k_proj.parameters());
        params.extend(self.v_proj.parameters());
        params.extend(self.o_proj.parameters());
        params
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut params = self.q_proj.parameters_mut();
        params.extend(self.k_proj.parameters_mut());
        params.extend(self.v_proj.parameters_mut());
        params.extend(self.o_proj.parameters_mut());
        params
    }
}

impl AttentionBlock for FullGqaAttention {
    fn id(&self) -> &str {
        "full_gqa"
    }

    fn step(&mut self, input: &Tensor, cache: &mut dyn KvCacheStrategy) -> MlResult<Tensor> {
        let q = self.q_proj.forward(input)?;
        let k = self.k_proj.forward(input)?;
        let v = self.v_proj.forward(input)?;
        cache.push(&k, &v)?;
        let attn = cache.attend(&q)?;
        self.o_proj.forward(&attn)
    }
}
