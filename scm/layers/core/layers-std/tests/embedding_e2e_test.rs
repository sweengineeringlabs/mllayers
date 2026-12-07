use mllayers_api::embedding::Embedding;
use mllayers_api::Layer;
use mllayers_std::TokenEmbedding;

#[test]
fn test_embedding_e2e() {
    let mut embed = TokenEmbedding::new("pruned_32k", 128, 16);
    assert_eq!(embed.id(), "pruned_32k");
    assert_eq!(embed.vocab_size(), 128);
    assert_eq!(embed.d_model(), 16);
    assert_eq!(embed.weight_bytes(), 128 * 16 * 4);
    let x = embed.embed_ids(&[3, 7]).unwrap();
    assert_eq!(x.shape(), &[2, 16]);
    assert_eq!(embed.forward(&x).unwrap().shape(), &[2, 128]);
}
