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

impl KvCacheStrategy for SpiKvCacheStrategy {
    fn id(&self) -> &str {
        "recurrent_state"
    }

    fn is_constant_memory(&self) -> bool {
        true
    }

    fn state_bytes(&self) -> usize {
        self.dim * self.dim * core::mem::size_of::<f32>()
    }

    fn push(
        &self,
        request: &PushKvCacheStrategyRequest<'_>,
    ) -> Result<PushKvCacheStrategyResponse, StateCacheError> {
        let k_vec = request.key().to_vec();
        let v_vec = request.val().to_vec();
        if k_vec.len() < self.dim || v_vec.len() < self.dim {
            return Err(StateCacheError::InvalidConfig(format!(
                "shape mismatch: expected [1, {}]",
                self.dim
            )));
        }
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.dim > 0 {
            let k_norm: f32 = k_vec[..self.dim].iter().map(|x| x * x).sum();
            let k_inv = if k_norm > 1e-12 {
                1.0 / k_norm.sqrt()
            } else {
                0.0
            };
            let mut retrieved = vec![0.0_f32; self.dim];
            for i in 0..self.dim {
                let ki = k_vec[i] * k_inv;
                let row = &guard[i * self.dim..(i + 1) * self.dim];
                for j in 0..self.dim {
                    retrieved[j] += row[j] * ki;
                }
            }
            for i in 0..self.dim {
                let ki = k_vec[i] * k_inv;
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
                "shape mismatch: expected [1, {}]",
                self.dim
            )));
        }
        let mut out = vec![0.0_f32; self.dim];
        if self.dim > 0 {
            let q_norm: f32 = q_vec[..self.dim].iter().map(|x| x * x).sum();
            let q_inv = if q_norm > 1e-12 {
                1.0 / q_norm.sqrt()
            } else {
                0.0
            };
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            for i in 0..self.dim {
                let qi = q_vec[i] * q_inv;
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
