/// Growing O(L) KV-cache for standard multi-head / grouped-query attention.
pub struct StandardKvCache {
    pub(crate) keys: Vec<Vec<f32>>,
    pub(crate) vals: Vec<Vec<f32>>,
    pub(crate) dim: usize,
}

impl StandardKvCache {
    pub fn new(dim: usize) -> Self {
        Self {
            keys: Vec::new(),
            vals: Vec::new(),
            dim,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
}

use mlautograd::{MlError, MlResult, Tensor};
use mllayers_api::state_cache::KvCacheStrategy;

impl KvCacheStrategy for StandardKvCache {
    fn id(&self) -> &str {
        "standard_kv"
    }

    fn is_constant_memory(&self) -> bool {
        false
    }

    fn state_bytes(&self) -> usize {
        (self.keys.len() + self.vals.len()) * self.dim * core::mem::size_of::<f32>()
    }

    fn push(&mut self, key: &Tensor, val: &Tensor) -> MlResult<()> {
        let k_vec = key.to_vec();
        let v_vec = val.to_vec();
        if k_vec.len() < self.dim || v_vec.len() < self.dim {
            return Err(MlError::ShapeMismatch {
                expected: vec![1, self.dim],
                got: key.shape().to_vec(),
            });
        }
        self.keys.push(k_vec[..self.dim].to_vec());
        self.vals.push(v_vec[..self.dim].to_vec());
        Ok(())
    }

    fn attend(&self, query: &Tensor) -> MlResult<Tensor> {
        let q_vec = query.to_vec();
        if q_vec.len() < self.dim {
            return Err(MlError::ShapeMismatch {
                expected: vec![1, self.dim],
                got: query.shape().to_vec(),
            });
        }
        if self.dim == 0 || self.keys.is_empty() {
            return Tensor::from_vec(vec![0.0_f32; self.dim], vec![1, self.dim])
                .map_err(MlError::TensorError);
        }
        let scale = 1.0 / (self.dim as f32).sqrt();
        let mut scores = Vec::with_capacity(self.keys.len());
        let mut max_score = f32::NEG_INFINITY;
        for k in &self.keys {
            let dot: f32 = q_vec[..self.dim].iter().zip(k.iter()).map(|(a, b)| a * b).sum();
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
        let mut out = vec![0.0_f32; self.dim];
        for (w, v) in scores.iter().zip(self.vals.iter()) {
            let weight = w * inv_sum;
            for j in 0..self.dim {
                out[j] += weight * v[j];
            }
        }
        Tensor::from_vec(out, vec![1, self.dim]).map_err(MlError::TensorError)
    }

    fn clear(&mut self) {
        self.keys.clear();
        self.vals.clear();
    }
}