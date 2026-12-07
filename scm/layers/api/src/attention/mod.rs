//! Attention theme contracts.
//!
//! ```compile_fail,E0603
//! use mllayer_api::attention::dto::*;
//! ```
//! ```compile_fail,E0603
//! use mllayer_api::attention::error::*;
//! ```
//! ```compile_fail,E0603
//! use mllayer_api::attention::traits::*;
//! ```

mod dto;
mod error;
mod traits;

pub use dto::{StepAttentionBlockRequest, StepAttentionBlockResponse};
pub use error::AttentionError;
pub use traits::AttentionBlock;
