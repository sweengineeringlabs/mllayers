use mlautograd::Tensor;
use state_cache_api::{
    AttendKvCacheStrategyRequest, AttendKvCacheStrategyResponse, KvCacheStrategy,
    PushKvCacheStrategyRequest, PushKvCacheStrategyResponse, StateCacheError,
};
use std::sync::Mutex;

pub(crate) struct SpiKvCacheStrategy {
    pub(crate) state: Mutex<Vec<f32>>,
    pub(crate) dim: usize,
    pub(crate) decay: f32,
}

impl Default for SpiKvCacheStrategy {
    fn default() -> Self {
        let dim = 4;
        Self {
            state: Mutex::new(vec![0.0; dim * dim]),
            dim,
            decay: 0.995,
        }
    }
}

impl KvCacheStrategy for SpiKvCacheStrategy {
    fn id(&self) -> &str {
        "recurrent_fixed_state"
    }

    fn is_constant_memory(&self) -> bool {
        true
    }

    fn state_bytes(&self) -> usize {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.len() * core::mem::size_of::<f32>()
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
        if self.dim > 0 {
            let norm_sq: f32 = k_vec[..self.dim].iter().map(|x| x * x).sum();
            let inv_norm = if norm_sq > 1e-12 { 1.0 / norm_sq.sqrt() } else { 0.0 };
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut retrieved = vec![0.0_f32; self.dim];
            for i in 0..self.dim {
                let ki = k_vec[i] * inv_norm;
                let row = &guard[i * self.dim..(i + 1) * self.dim];
                for j in 0..self.dim {
                    retrieved[j] += row[j] * ki;
                }
            }
            for i in 0..self.dim {
                let ki = k_vec[i] * inv_norm;
                let row = &mut guard[i * self.dim..(i + 1) * self.dim];
                for j in 0..self.dim {
                    row[j] = self.decay * row[j] + ki * (v_vec[j] - retrieved[j]);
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
        if q_vec.len() < self.dim {
            return Err(StateCacheError::InvalidConfig(format!(
                "shape mismatch: expected [1, {}], got {:?}",
                self.dim,
                request.query().shape()
            )));
        }
        let mut out = vec![0.0_f32; self.dim];
        if self.dim > 0 {
            let norm_sq: f32 = q_vec[..self.dim].iter().map(|x| x * x).sum();
            let inv_norm = if norm_sq > 1e-12 { 1.0 / norm_sq.sqrt() } else { 0.0 };
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            for i in 0..self.dim {
                let qi = q_vec[i] * inv_norm;
                let row = &guard[i * self.dim..(i + 1) * self.dim];
                for j in 0..self.dim {
                    out[j] += row[j] * qi;
                }
            }
        }
        let tensor = Tensor::from_vec(out, vec![1, self.dim])
            .map_err(|e| StateCacheError::InvalidConfig(e.to_string()))?;
        Ok(AttendKvCacheStrategyResponse::new(tensor))
    }

    fn clear(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for v in guard.iter_mut() {
            *v = 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_recurrent_state_constant_memory_and_step() {
        let kv = SpiKvCacheStrategy::default();
        assert!(kv.is_constant_memory());
        let initial_bytes = kv.state_bytes();
        assert!(initial_bytes > 0);
        let k = Tensor::from_vec(vec![1.0, 0.0, 0.0, 0.0], vec![1, 4]).expect("k");
        let v = Tensor::from_vec(vec![2.0, 4.0, 6.0, 8.0], vec![1, 4]).expect("v");
        kv.push(&PushKvCacheStrategyRequest::new(&k, &v)).expect("push");
        assert_eq!(kv.state_bytes(), initial_bytes);
        let out = kv.attend(&AttendKvCacheStrategyRequest::new(&k)).expect("attend");
        assert_eq!(out.output().to_vec(), vec![2.0, 4.0, 6.0, 8.0]);
        kv.clear();
        assert_eq!(kv.state_bytes(), initial_bytes);
    }
}
