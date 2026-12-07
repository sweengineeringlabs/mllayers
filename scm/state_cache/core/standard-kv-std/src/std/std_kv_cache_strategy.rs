use super::kv_cache_strategy_local::StandardKvCacheState;
use mlautograd::Tensor;
use state_cache_api::{
    AttendKvCacheStrategyRequest, AttendKvCacheStrategyResponse, KvCacheStrategy,
    PushKvCacheStrategyRequest, PushKvCacheStrategyResponse, StateCacheError,
};
use std::sync::Mutex;

pub(crate) struct StdKvCacheStrategy {
    pub(crate) state: Mutex<StandardKvCacheState>,
    pub(crate) dim: usize,
}

impl Default for StdKvCacheStrategy {
    fn default() -> Self {
        Self {
            state: Mutex::new(StandardKvCacheState {
                keys: Vec::new(),
                vals: Vec::new(),
            }),
            dim: 4,
        }
    }
}

impl KvCacheStrategy for StdKvCacheStrategy {
    fn id(&self) -> &str {
        "standard_kv"
    }

    fn is_constant_memory(&self) -> bool {
        false
    }

    fn state_bytes(&self) -> usize {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (guard.keys.len() + guard.vals.len()) * self.dim * core::mem::size_of::<f32>()
    }

    fn push(
        &self,
        request: &PushKvCacheStrategyRequest<'_>,
    ) -> Result<PushKvCacheStrategyResponse, StateCacheError> {
        let k_vec = request.key().to_vec();
        let v_vec = request.val().to_vec();
        if k_vec.len() < self.dim || v_vec.len() < self.dim {
            return Err(StateCacheError::InvalidConfig(format!(
                "shape mismatch: expected [1, {}], got {:?}",
                self.dim,
                request.key().shape()
            )));
        }
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.keys.push(k_vec[..self.dim].to_vec());
        guard.vals.push(v_vec[..self.dim].to_vec());
        Ok(PushKvCacheStrategyResponse::new(true))
    }

    fn attend(
        &self,
        request: &AttendKvCacheStrategyRequest<'_>,
    ) -> Result<AttendKvCacheStrategyResponse, StateCacheError> {
        let q_vec = request.query().to_vec();
        if q_vec.len() < self.dim {
            return Err(StateCacheError::InvalidConfig(format!(
                "shape mismatch: expected [1, {}], got {:?}",
                self.dim,
                request.query().shape()
            )));
        }
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.dim == 0 || guard.keys.is_empty() {
            let out = Tensor::from_vec(vec![0.0_f32; self.dim], vec![1, self.dim])
                .map_err(|e| StateCacheError::InvalidConfig(e.to_string()))?;
            return Ok(AttendKvCacheStrategyResponse::new(out));
        }
        let scale = 1.0 / (self.dim as f32).sqrt();
        let mut scores = Vec::with_capacity(guard.keys.len());
        let mut max_score = f32::NEG_INFINITY;
        for k in &guard.keys {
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
        for (w, v) in scores.iter().zip(guard.vals.iter()) {
            let weight = w * inv_sum;
            for j in 0..self.dim {
                out[j] += weight * v[j];
            }
        }
        let tensor = Tensor::from_vec(out, vec![1, self.dim])
            .map_err(|e| StateCacheError::InvalidConfig(e.to_string()))?;
        Ok(AttendKvCacheStrategyResponse::new(tensor))
    }

    fn clear(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.keys.clear();
        guard.vals.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_standard_kv_push_attend_and_clear() {
        let kv = StdKvCacheStrategy::default();
        assert!(!kv.is_constant_memory());
        assert_eq!(kv.state_bytes(), 0);
        let k = Tensor::from_vec(vec![1.0, 0.0, 0.0, 0.0], vec![1, 4]).expect("k");
        let v = Tensor::from_vec(vec![2.0, 4.0, 6.0, 8.0], vec![1, 4]).expect("v");
        kv.push(&PushKvCacheStrategyRequest::new(&k, &v)).expect("push");
        assert!(kv.state_bytes() > 0);
        let out = kv.attend(&AttendKvCacheStrategyRequest::new(&k)).expect("attend");
        assert_eq!(out.output().to_vec(), vec![2.0, 4.0, 6.0, 8.0]);
        kv.clear();
        assert_eq!(kv.state_bytes(), 0);
    }
}
