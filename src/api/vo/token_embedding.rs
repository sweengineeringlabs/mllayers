use mlautograd::Tensor;

/// Trainable token embedding & tied LM-head projection table `[vocab_size, d_model]`.
pub struct TokenEmbedding {
    pub(crate) id: String,
    pub(crate) vocab_size: usize,
    pub(crate) d_model: usize,
    pub(crate) weight: Tensor,
}

impl TokenEmbedding {
    pub fn new(id: impl Into<String>, vocab_size: usize, d_model: usize) -> Self {
        let scale = 1.0 / (d_model.max(1) as f32).sqrt();
        let mut weight = Tensor::randn([vocab_size, d_model]).mul_scalar_raw(scale);
        weight.set_requires_grad(true);
        Self {
            id: id.into(),
            vocab_size,
            d_model,
            weight,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn d_model(&self) -> usize {
        self.d_model
    }
}
