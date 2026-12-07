//! Normalization contracts for `mllayers`.
//!
//! ```compile_fail,E0603
//! use normalization_api::builder::*;
//! ```
//! ```compile_fail,E0603
//! use normalization_api::dto::*;
//! ```
//! ```compile_fail,E0603
//! use normalization_api::error::*;
//! ```
//! ```compile_fail,E0603
//! use normalization_api::traits::*;
//! ```

mod builder;
mod dto;
mod error;
mod traits;

pub use builder::{BuilderError, NormalizerBuilder};
pub use dto::{NormalizeNormRequest, NormalizeNormResponse};
pub use error::normalization_error::NormalizationError;
pub use traits::norm::Norm;
pub use traits::normalizer_svc::NormalizerSvc;
