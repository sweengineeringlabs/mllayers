//! Neural-network layer API contracts and value objects.
//!
//! ```compile_fail,E0603
//! use mllayers::api::error::*;
//! ```
//! ```compile_fail,E0603
//! use mllayers::api::traits::*;
//! ```
//! ```compile_fail,E0603
//! use mllayers::api::vo::*;
//! ```

pub(crate) mod error;
pub(crate) mod traits;
pub(crate) mod vo;

pub use error::layer_error::LayerError;
pub use traits::attention_block::AttentionBlock;
pub use traits::batch_norm1d_backward::BatchNorm1dBackward;
pub use traits::embedding::Embedding;
pub use traits::kv_cache_strategy::KvCacheStrategy;
pub use traits::layer::Layer;
pub use traits::memory_store::MemoryStore;
pub use traits::validator::Validator;
pub use vo::batch_norm1d::BatchNorm1d;
pub use vo::batch_norm1d_builder::BatchNorm1dBuilder;
pub use vo::conv1d::Conv1d;
pub use vo::conv1d_builder::Conv1dBuilder;
pub use vo::dropout::Dropout;
pub use vo::full_gqa_attention::FullGqaAttention;
pub use vo::gated_deltanet::GatedDeltaNet;
pub use vo::gelu::Gelu;
pub use vo::hash_engram_store::HashEngramStore;
pub use vo::layer_norm::LayerNorm;
pub use vo::linear::Linear;
pub use vo::lora_linear::LoraLinear;
pub use vo::no_memory_store::NoMemoryStore;
pub use vo::recurrent_fixed_state::RecurrentFixedState;
pub use vo::relu::Relu;
pub use vo::sequential::Sequential;
pub use vo::sigmoid::Sigmoid;
pub use vo::silu::Silu;
pub use vo::standard_kv_cache::StandardKvCache;
pub use vo::tanh::Tanh;
pub use vo::token_embedding::TokenEmbedding;
