//! Validation theme contracts.
//!
//! ```compile_fail,E0603
//! use mllayer_api::validation::error::*;
//! ```
//! ```compile_fail,E0603
//! use mllayer_api::validation::traits::*;
//! ```

mod error;
mod traits;

pub use error::ValidationError;
pub use traits::Validator;
