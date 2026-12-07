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
