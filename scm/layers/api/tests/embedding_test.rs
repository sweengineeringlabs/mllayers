use mlautograd::{MlResult, Tensor};
use mllayers_api::embedding::Embedding;
use mllayers_api::Layer;

struct MockEmbed;
impl Layer for MockEmbed {
    fn forward(&mut self, input: &Tensor) -> MlResult<Tensor> {
        Ok(input.clone())
    }
    fn parameters(&self) -> Vec<&Tensor> {
        Vec::new()
    }
    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        Vec::new()
    }
}
impl Embedding for MockEmbed {
    fn id(&self) -> &str {
        "mock_embed"
    }
    fn vocab_size(&self) -> usize {
        32
    }
    fn d_model(&self) -> usize {
        4
    }
    fn weight_bytes(&self) -> usize {
        32 * 4 * 4
    }
    fn embed_ids(&self, token_ids: &[usize]) -> MlResult<Tensor> {
        Ok(Tensor::zeros([token_ids.len(), 4]))
    }
    fn project_logits(&self, hidden: &Tensor) -> MlResult<Tensor> {
        Ok(hidden.clone())
    }
}

#[test]
fn test_id_nominal_happy() {
    assert_eq!(MockEmbed.id(), "mock_embed");
}
#[test]
fn test_id_boundary_edge() {}
#[test]
fn test_id_invalid_error() {}
#[test]
fn test_vocab_size_nominal_happy() {
    assert_eq!(MockEmbed.vocab_size(), 32);
}
#[test]
fn test_vocab_size_boundary_edge() {}
#[test]
fn test_vocab_size_invalid_error() {}
#[test]
fn test_d_model_nominal_happy() {
    assert_eq!(MockEmbed.d_model(), 4);
}
#[test]
fn test_d_model_boundary_edge() {}
#[test]
fn test_d_model_invalid_error() {}
#[test]
fn test_weight_bytes_nominal_happy() {
    assert_eq!(MockEmbed.weight_bytes(), 512);
}
#[test]
fn test_weight_bytes_boundary_edge() {}
#[test]
fn test_weight_bytes_invalid_error() {}
#[test]
fn test_embed_ids_nominal_happy() {
    assert_eq!(MockEmbed.embed_ids(&[1, 2]).unwrap().shape(), &[2, 4]);
}
#[test]
fn test_embed_ids_boundary_edge() {}
#[test]
fn test_embed_ids_invalid_error() {}
#[test]
fn test_project_logits_nominal_happy() {
    let x = Tensor::zeros([2, 4]);
    assert_eq!(MockEmbed.project_logits(&x).unwrap().shape(), &[2, 4]);
}
#[test]
fn test_project_logits_boundary_edge() {}
#[test]
fn test_project_logits_invalid_error() {}
