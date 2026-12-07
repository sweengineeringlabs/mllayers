//! Activation contracts for `mllayers`.
//!
//! ```compile_fail,E0603
//! use activation_api::builder::*;
//! ```
//! ```compile_fail,E0603
//! use activation_api::dto::*;
//! ```
//! ```compile_fail,E0603
//! use activation_api::error::*;
//! ```
//! ```compile_fail,E0603
//! use activation_api::traits::*;
//! ```

mod builder;
mod dto;
mod error;
mod traits;

pub use builder::{ActivatorBuilder, BuilderError};
pub use dto::{ActivateActivationRequest, ActivateActivationResponse};
pub use error::activation_error::ActivationError;
pub use traits::activation::Activation;
pub use traits::activator_svc::ActivatorSvc;
