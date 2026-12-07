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
