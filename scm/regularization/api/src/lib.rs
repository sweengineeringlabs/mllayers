//! Regularization contracts for `mllayers`.
//!
//! ```compile_fail,E0603
//! use regularization_api::builder::*;
//! ```
//! ```compile_fail,E0603
//! use regularization_api::dto::*;
//! ```
//! ```compile_fail,E0603
//! use regularization_api::error::*;
//! ```
//! ```compile_fail,E0603
//! use regularization_api::traits::*;
//! ```

mod builder;
mod dto;
mod error;
mod traits;

pub use builder::{BuilderError, RegularizerBuilder};
pub use dto::{RegularizeRegularizerRequest, RegularizeRegularizerResponse};
pub use error::regularization_error::RegularizationError;
pub use traits::regularizer::Regularizer;
pub use traits::regularizer_svc::RegularizerSvc;
