//! PositionalEncoding contracts for `mllayers`.
//!
//! ```compile_fail,E0603
//! use positional_api::builder::*;
//! ```
//! ```compile_fail,E0603
//! use positional_api::dto::*;
//! ```
//! ```compile_fail,E0603
//! use positional_api::error::*;
//! ```
//! ```compile_fail,E0603
//! use positional_api::traits::*;
//! ```

mod builder;
mod dto;
mod error;
mod traits;

pub use builder::{PositionerBuilder, BuilderError};
pub use dto::{EncodePositionalEncodingRequest, EncodePositionalEncodingResponse};
pub use error::positional_error::PositionalError;
pub use traits::positional_encoding::PositionalEncoding;
pub use traits::positioner_svc::PositionerSvc;
