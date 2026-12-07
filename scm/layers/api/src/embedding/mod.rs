//! Embedding theme contracts.
//!
//! ```compile_fail,E0603
//! use mllayers_api::embedding::error::*;
//! ```
//! ```compile_fail,E0603
//! use mllayers_api::embedding::traits::*;
//! ```

mod error;
mod traits;

pub use error::EmbeddingError;
pub use traits::Embedding;
