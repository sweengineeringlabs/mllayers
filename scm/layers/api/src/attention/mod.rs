//! Attention theme contracts.
//!
//! ```compile_fail,E0603
//! use mllayer_api::attention::error::*;
//! ```
//! ```compile_fail,E0603
//! use mllayer_api::attention::traits::*;
//! ```

mod error;
mod traits;

pub use error::AttentionError;
pub use traits::AttentionBlock;
