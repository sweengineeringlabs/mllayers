//! FfnBlockalization contracts for `mllayers`.
//!
//! ```compile_fail,E0603
//! use ffn_api::builder::*;
//! ```
//! ```compile_fail,E0603
//! use ffn_api::dto::*;
//! ```
//! ```compile_fail,E0603
//! use ffn_api::error::*;
//! ```
//! ```compile_fail,E0603
//! use ffn_api::traits::*;
//! ```

mod builder;
mod dto;
mod error;
mod traits;

pub use builder::{BuilderError, FeedForwarderBuilder};
pub use dto::{ForwardFfnBlockRequest, ForwardFfnBlockResponse};
pub use error::ffn_error::FfnError;
pub use traits::ffn_block::FfnBlock;
pub use traits::feed_forwarder_svc::FeedForwarderSvc;
