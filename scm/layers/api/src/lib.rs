//! Architecture 4.0 contracts for `mllayers`.
//!
//! ```compile_fail,E0603
//! use mllayer_api::builder::*;
//! ```
//! ```compile_fail,E0603
//! use mllayer_api::dto::*;
//! ```
//! ```compile_fail,E0603
//! use mllayer_api::error::*;
//! ```
//! ```compile_fail,E0603
//! use mllayer_api::traits::*;
//! ```

mod builder;
mod dto;
mod error;
mod traits;

pub use builder::{BuilderError, LayerBuilder};
pub use dto::{ForwardLayerRequest, ForwardLayerResponse};
pub use error::layer_error::LayerError;
pub use traits::layer::Layer;
pub use traits::layer_svc::LayerSvc;
