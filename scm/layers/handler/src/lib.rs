//! Stateless dispatch handler for $d.
//!
//! ```compile_fail,E0603
//! use layers_handler::layers_service_handler::*;
//! ```

#![deny(unsafe_code)]

mod layers_service_handler;

pub use self::layers_service_handler::LayersServiceHandler;
