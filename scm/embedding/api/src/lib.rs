//! Embedding contracts for `mllayers`.
//!
//! ```compile_fail,E0603
//! use embedding_api::builder::*;
//! ```
//! ```compile_fail,E0603
//! use embedding_api::dto::*;
//! ```
//! ```compile_fail,E0603
//! use embedding_api::error::*;
//! ```
//! ```compile_fail,E0603
//! use embedding_api::traits::*;
//! ```

mod builder;
mod dto;
mod error;
mod traits;

pub use builder::{BuilderError, EmbedderBuilder};
pub use dto::{
    EmbedIdsEmbeddingRequest, EmbedIdsEmbeddingResponse, ProjectLogitsEmbeddingRequest,
    ProjectLogitsEmbeddingResponse,
};
pub use error::embedding_error::EmbeddingError;
pub use traits::embedder_svc::EmbedderSvc;
pub use traits::embedding::Embedding;
