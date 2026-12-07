/// Constant-memory O(1) delta-rule recurrent state matrix `S` of shape `[dim, dim]`.
pub struct RecurrentFixedState {
    pub(crate) state: Vec<f32>,
    pub(crate) dim: usize,
    pub(crate) decay: f32,
}

impl RecurrentFixedState {
    pub fn new(dim: usize, decay: f32) -> Self {
        Self {
            state: vec![0.0; dim * dim],
            dim,
            decay,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn decay(&self) -> f32 {
        self.decay
    }
}

use mlautograd::{MlError, MlResult, Tensor};
use mllayers_api::state_cache::KvCacheStrategy;

impl KvCacheStrategy for RecurrentFixedState {
    fn id(&self) -> &str {
        "recurrent_fixed_state"
    }

    fn is_constant_memory(&self) -> bool {
        true
    }

    fn state_bytes(&self) -> usize {
        self.state.len() * core::mem::size_of::<f32>()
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
        if self.dim == 0 {
            return Ok(());
        }
        let norm_sq: f32 = k_vec[..self.dim].iter().map(|x| x * x).sum();
        let inv_norm = if norm_sq > 1e-12 {
            1.0 / norm_sq.sqrt()
        } else {
            0.0
        };
        let mut retrieved = vec![0.0_f32; self.dim];
        for i in 0..self.dim {
            let ki = k_vec[i] * inv_norm;
            let row = &self.state[i * self.dim..(i + 1) * self.dim];
            for j in 0..self.dim {
                retrieved[j] += row[j] * ki;
            }
        }
        for i in 0..self.dim {
            let ki = k_vec[i] * inv_norm;
            let row = &mut self.state[i * self.dim..(i + 1) * self.dim];
            for j in 0..self.dim {
                let delta = v_vec[j] - retrieved[j];
                row[j] = self.decay * row[j] + ki * delta;
            }
        }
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
        let mut out = vec![0.0_f32; self.dim];
        if self.dim == 0 {
            return Tensor::from_vec(out, vec![1, self.dim]).map_err(MlError::TensorError);
        }
        let norm_sq: f32 = q_vec[..self.dim].iter().map(|x| x * x).sum();
        let inv_norm = if norm_sq > 1e-12 {
            1.0 / norm_sq.sqrt()
        } else {
            0.0
        };
        for i in 0..self.dim {
            let qi = q_vec[i] * inv_norm;
            let row = &self.state[i * self.dim..(i + 1) * self.dim];
            for j in 0..self.dim {
                out[j] += row[j] * qi;
            }
        }
        Tensor::from_vec(out, vec![1, self.dim]).map_err(MlError::TensorError)
    }

    fn clear(&mut self) {
        for slot in &mut self.state {
            *slot = 0.0;
        }
    }
}