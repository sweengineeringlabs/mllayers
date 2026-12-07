use mllayers::{Embedding, Layer, TokenEmbedding};

#[test]
fn test_embedding_embed_ids_and_project_logits() {
    let mut embed = TokenEmbedding::new("pruned_32k", 128, 16);
    assert_eq!(embed.id(), "pruned_32k");
    assert_eq!(embed.vocab_size(), 128);
    assert_eq!(embed.d_model(), 16);
    assert_eq!(embed.weight_bytes(), 128 * 16 * 4);
    let x = embed.embed_ids(&[3, 7]).unwrap();
    assert_eq!(x.shape(), &[2, 16]);
    let logits = embed.forward(&x).unwrap();
    assert_eq!(logits.shape(), &[2, 128]);
}
