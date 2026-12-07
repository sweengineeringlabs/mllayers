use super::kv_cache_strategy_local::{RecurrentFixedState, StandardKvCache};
use mlautograd::Tensor;
use mllayer_api::state_cache::{
    AttendKvCacheStrategyRequest, AttendKvCacheStrategyResponse, KvCacheStrategy,
    PushKvCacheStrategyRequest, PushKvCacheStrategyResponse, StateCacheError,
};

/// Standard pure-Rust KV cache / state retention strategy.
pub(crate) enum StdKvCacheStrategy {
    Standard(StandardKvCache),
    Recurrent(RecurrentFixedState),
}

impl KvCacheStrategy for StdKvCacheStrategy {
    fn id(&self) -> &str {
        match self {
            Self::Standard(_) => "standard_kv",
            Self::Recurrent(_) => "recurrent_fixed_state",
        }
    }

    fn is_constant_memory(&self) -> bool {
        match self {
            Self::Standard(_) => false,
            Self::Recurrent(_) => true,
        }
    }

    fn state_bytes(&self) -> usize {
        match self {
            Self::Standard(c) => {
                let guard = c.state.lock().unwrap_or_else(|e| e.into_inner());
                (guard.keys.len() + guard.vals.len()) * c.dim * core::mem::size_of::<f32>()
            }
            Self::Recurrent(r) => {
                let guard = r.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.len() * core::mem::size_of::<f32>()
            }
        }
    }

    fn push(
        &self,
        request: &PushKvCacheStrategyRequest<'_>,
    ) -> Result<PushKvCacheStrategyResponse, StateCacheError> {
        let k_vec = request.key().to_vec();
        let v_vec = request.val().to_vec();
        match self {
            Self::Standard(c) => {
                if k_vec.len() < c.dim || v_vec.len() < c.dim {
                    return Err(StateCacheError::InvalidConfig(format!(
                        "shape mismatch: expected [1, {}], got {:?}",
                        c.dim,
                        request.key().shape()
                    )));
                }
                let mut guard = c.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.keys.push(k_vec[..c.dim].to_vec());
                guard.vals.push(v_vec[..c.dim].to_vec());
            }
            Self::Recurrent(r) => {
                if k_vec.len() < r.dim || v_vec.len() < r.dim {
                    return Err(StateCacheError::InvalidConfig(format!(
                        "shape mismatch: expected [1, {}], got {:?}",
                        r.dim,
                        request.key().shape()
                    )));
                }
                if r.dim > 0 {
                    let norm_sq: f32 = k_vec[..r.dim].iter().map(|x| x * x).sum();
                    let inv_norm = if norm_sq > 1e-12 { 1.0 / norm_sq.sqrt() } else { 0.0 };
                    let mut guard = r.state.lock().unwrap_or_else(|e| e.into_inner());
                    let mut retrieved = vec![0.0_f32; r.dim];
                    for i in 0..r.dim {
                        let ki = k_vec[i] * inv_norm;
                        let row = &guard[i * r.dim..(i + 1) * r.dim];
                        for j in 0..r.dim {
                            retrieved[j] += row[j] * ki;
                        }
                    }
                    for i in 0..r.dim {
                        let ki = k_vec[i] * inv_norm;
                        let row = &mut guard[i * r.dim..(i + 1) * r.dim];
                        for j in 0..r.dim {
                            row[j] = r.decay * row[j] + ki * (v_vec[j] - retrieved[j]);
                        }
                    }
                }
            }
        }
        Ok(PushKvCacheStrategyResponse::new(true))
    }

    fn attend(
        &self,
        request: &AttendKvCacheStrategyRequest<'_>,
    ) -> Result<AttendKvCacheStrategyResponse, StateCacheError> {
        let q_vec = request.query().to_vec();
        let out = match self {
            Self::Standard(c) => {
                if q_vec.len() < c.dim {
                    return Err(StateCacheError::InvalidConfig(format!(
                        "shape mismatch: expected [1, {}], got {:?}",
                        c.dim,
                        request.query().shape()
                    )));
                }
                let guard = c.state.lock().unwrap_or_else(|e| e.into_inner());
                if c.dim == 0 || guard.keys.is_empty() {
                    Tensor::from_vec(vec![0.0_f32; c.dim], vec![1, c.dim])
                        .map_err(|e| StateCacheError::InvalidConfig(e.to_string()))?
                } else {
                    let scale = 1.0 / (c.dim as f32).sqrt();
                    let mut scores = Vec::with_capacity(guard.keys.len());
                    let mut max_score = f32::NEG_INFINITY;
                    for k in &guard.keys {
                        let dot: f32 = q_vec[..c.dim].iter().zip(k.iter()).map(|(a, b)| a * b).sum();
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
                    let mut out = vec![0.0_f32; c.dim];
                    for (w, v) in scores.iter().zip(guard.vals.iter()) {
                        let weight = w * inv_sum;
                        for j in 0..c.dim {
                            out[j] += weight * v[j];
                        }
                    }
                    Tensor::from_vec(out, vec![1, c.dim])
                        .map_err(|e| StateCacheError::InvalidConfig(e.to_string()))?
                }
            }
            Self::Recurrent(r) => {
                if q_vec.len() < r.dim {
                    return Err(StateCacheError::InvalidConfig(format!(
                        "shape mismatch: expected [1, {}], got {:?}",
                        r.dim,
                        request.query().shape()
                    )));
                }
                let mut out = vec![0.0_f32; r.dim];
                if r.dim > 0 {
                    let norm_sq: f32 = q_vec[..r.dim].iter().map(|x| x * x).sum();
                    let inv_norm = if norm_sq > 1e-12 { 1.0 / norm_sq.sqrt() } else { 0.0 };
                    let guard = r.state.lock().unwrap_or_else(|e| e.into_inner());
                    for i in 0..r.dim {
                        let qi = q_vec[i] * inv_norm;
                        let row = &guard[i * r.dim..(i + 1) * r.dim];
                        for j in 0..r.dim {
                            out[j] += row[j] * qi;
                        }
                    }
                }
                Tensor::from_vec(out, vec![1, r.dim])
                    .map_err(|e| StateCacheError::InvalidConfig(e.to_string()))?
            }
        };
        Ok(AttendKvCacheStrategyResponse::new(out))
    }

    fn clear(&self) {
        match self {
            Self::Standard(c) => {
                let mut guard = c.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.keys.clear();
                guard.vals.clear();
            }
            Self::Recurrent(r) => {
                let mut guard = r.state.lock().unwrap_or_else(|e| e.into_inner());
                for v in guard.iter_mut() {
                    *v = 0.0;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::kv_cache_strategy_local::StandardKvCacheState;
    use std::sync::Mutex;

    #[test]
    fn test_standard_and_recurrent_caches_happy() {
        let std_cache = StdKvCacheStrategy::Standard(StandardKvCache {
            state: Mutex::new(StandardKvCacheState {
                keys: Vec::new(),
                vals: Vec::new(),
            }),
            dim: 4,
        });
        assert!(!std_cache.is_constant_memory());
        let t = Tensor::randn([1, 4]);
        std_cache.push(&PushKvCacheStrategyRequest::new(&t, &t)).expect("push");
        assert!(std_cache.state_bytes() > 0);
        assert_eq!(std_cache.attend(&AttendKvCacheStrategyRequest::new(&t)).expect("attend").output().shape(), &[1, 4]);
        std_cache.clear();
        assert_eq!(std_cache.state_bytes(), 0);

        let rec_cache = StdKvCacheStrategy::Recurrent(RecurrentFixedState {
            state: Mutex::new(vec![0.0; 16]),
            dim: 4,
            decay: 0.99,
        });
        assert!(rec_cache.is_constant_memory());
        assert_eq!(rec_cache.state_bytes(), 64);
        rec_cache.push(&PushKvCacheStrategyRequest::new(&t, &t)).expect("push");
        assert_eq!(rec_cache.attend(&AttendKvCacheStrategyRequest::new(&t)).expect("attend").output().shape(), &[1, 4]);
    }
}
