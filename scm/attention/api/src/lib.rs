//! Attention contracts for `mllayers`.
//!
//! ```compile_fail,E0603
//! use attention_api::builder::*;
//! ```
//! ```compile_fail,E0603
//! use attention_api::dto::*;
//! ```
//! ```compile_fail,E0603
//! use attention_api::error::*;
//! ```
//! ```compile_fail,E0603
//! use attention_api::traits::*;
//! ```

mod builder;
mod dto;
mod error;
mod traits;

pub use builder::{AttenderBuilder, BuilderError};
pub use dto::{StepAttentionBlockRequest, StepAttentionBlockResponse};
pub use error::attention_error::AttentionError;
pub use traits::attender_svc::AttenderSvc;
pub use traits::attention_block::AttentionBlock;
