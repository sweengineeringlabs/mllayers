//! Embedding theme contracts.
//!
//! ```compile_fail,E0603
//! use mllayer_api::embedding::dto::*;
//! ```
//! ```compile_fail,E0603
//! use mllayer_api::embedding::error::*;
//! ```
//! ```compile_fail,E0603
//! use mllayer_api::embedding::traits::*;
//! ```

mod dto;
mod error;
mod traits;

pub use dto::{
    EmbedIdsEmbeddingRequest, EmbedIdsEmbeddingResponse, ProjectLogitsEmbeddingRequest,
    ProjectLogitsEmbeddingResponse,
};
pub use error::EmbeddingError;
pub use traits::Embedding;
