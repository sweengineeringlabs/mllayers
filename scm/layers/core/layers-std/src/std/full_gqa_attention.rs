use super::linear::Linear;

/// Grouped-Query Full Attention (`O(L)` KV-cache) layer with trainable Q/K/V/O projections.
pub struct FullGqaAttention {
    pub(crate) n_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) q_proj: Linear,
    pub(crate) k_proj: Linear,
    pub(crate) v_proj: Linear,
    pub(crate) o_proj: Linear,
}

impl FullGqaAttention {
    pub fn new(n_heads: usize, head_dim: usize) -> Self {
        let d_model = n_heads * head_dim;
        Self {
            n_heads,
            head_dim,
            q_proj: Linear::new(d_model, d_model),
            k_proj: Linear::new(d_model, d_model),
            v_proj: Linear::new(d_model, d_model),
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
use super::standard_kv_cache::StandardKvCache;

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