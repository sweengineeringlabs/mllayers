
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

use mlautograd::{MlError, MlResult, Tensor};
use mllayers_api::embedding::Embedding;
use mllayers_api::Layer;

impl Layer for TokenEmbedding {
    fn forward(&mut self, input: &Tensor) -> MlResult<Tensor> {
        self.project_logits(input)
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![&self.weight]
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        vec![&mut self.weight]
    }
}

impl Embedding for TokenEmbedding {
    fn id(&self) -> &str {
        &self.id
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn d_model(&self) -> usize {
        self.d_model
    }

    fn weight_bytes(&self) -> usize {
        self.vocab_size * self.d_model * core::mem::size_of::<f32>()
    }

    fn embed_ids(&self, token_ids: &[usize]) -> MlResult<Tensor> {
        let table = self.weight.to_vec();
        let mut out = Vec::with_capacity(token_ids.len() * self.d_model);
        for &tok in token_ids {
            let idx = tok % self.vocab_size.max(1);
            let start = idx * self.d_model;
            out.extend_from_slice(&table[start..start + self.d_model]);
        }
        Tensor::from_vec(out, vec![token_ids.len(), self.d_model]).map_err(MlError::TensorError)
    }

    fn project_logits(&self, hidden: &Tensor) -> MlResult<Tensor> {
        let weight_t = self.weight.transpose_raw(-1, -2)?;
        Ok(hidden.matmul_raw(&weight_t)?)
    }
}