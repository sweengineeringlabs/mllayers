use attention_api::AttentionError;
use mlautograd::Tensor;
use std::sync::Mutex;

pub(crate) struct Proj {
    pub(crate) weight: Tensor,
    pub(crate) bias: Tensor,
}

impl Proj {
    pub(crate) fn new(dim: usize) -> Self {
        let scale = (6.0_f32 / (dim * 2) as f32).sqrt();
        let mut weight = Tensor::randn([dim, dim]).mul_scalar_raw(scale);
        weight.set_requires_grad(true);
        let mut bias = Tensor::zeros([dim]);
        bias.set_requires_grad(true);
        Self { weight, bias }
    }

    pub(crate) fn forward(&self, input: &Tensor) -> Result<Tensor, AttentionError> {
        let wt = self
            .weight
            .transpose_raw(-1, -2)
            .map_err(|e| AttentionError::InvalidConfig(e.to_string()))?;
        input
            .matmul_raw(&wt)
            .map_err(|e| AttentionError::InvalidConfig(e.to_string()))?
            .add_raw(&self.bias)
            .map_err(|e| AttentionError::InvalidConfig(e.to_string()))
    }
}

pub(crate) struct RecurrentState {
    pub(crate) state: Vec<f32>,
    pub(crate) dim: usize,
    pub(crate) decay: f32,
}

impl RecurrentState {
    pub(crate) fn new(dim: usize, decay: f32) -> Mutex<Self> {
        Mutex::new(Self {
            state: vec![0.0; dim * dim],
            dim,
            decay,
        })
    }
}
