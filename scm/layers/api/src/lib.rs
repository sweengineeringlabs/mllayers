//! Architecture 4.0 contracts for `mllayers`.
//!
//! ```compile_fail,E0603
//! use mllayers_api::error::*;
//! ```
//! ```compile_fail,E0603
//! use mllayers_api::traits::*;
//! ```

mod error;
mod traits;

pub use error::layer_error::LayerError;
pub use traits::attention_block::AttentionBlock;
pub use traits::embedding::Embedding;
pub use traits::kv_cache_strategy::KvCacheStrategy;
pub use traits::layer::Layer;
pub use traits::memory_store::MemoryStore;
pub use traits::validator::Validator;
