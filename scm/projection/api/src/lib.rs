//! Projection contracts for `mllayers`.
//!
//! ```compile_fail,E0603
//! use projection_api::builder::*;
//! ```
//! ```compile_fail,E0603
//! use projection_api::dto::*;
//! ```
//! ```compile_fail,E0603
//! use projection_api::error::*;
//! ```
//! ```compile_fail,E0603
//! use projection_api::traits::*;
//! ```

mod builder;
mod dto;
mod error;
mod traits;

pub use builder::{BuilderError, ProjectorBuilder};
pub use dto::{ProjectProjectionRequest, ProjectProjectionResponse};
pub use error::projection_error::ProjectionError;
pub use traits::projection::Projection;
pub use traits::projector_svc::ProjectorSvc;
