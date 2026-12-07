use mlautograd::{MlError, MlResult, Tensor};
use crate::api::traits::embedding::Embedding;
use crate::api::traits::layer::Layer;
use crate::api::types::token_embedding::TokenEmbedding;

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
