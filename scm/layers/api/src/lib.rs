//! Architecture 4.0 contracts for `mllayers`.
//!
//! ```compile_fail,E0603
//! use mllayers_api::builder::*;
//! ```
//! ```compile_fail,E0603
//! use mllayers_api::error::*;
//! ```
//! ```compile_fail,E0603
//! use mllayers_api::traits::*;
//! ```

pub mod attention;
pub mod embedding;
pub mod memory;
pub mod state_cache;

mod builder;
mod error;
mod traits;

pub use builder::{BuilderError, LayersBuilder};
pub use error::layer_error::LayerError;
pub use traits::layer::Layer;
pub use traits::layers_svc::LayersSvc;
pub use traits::validator::Validator;
