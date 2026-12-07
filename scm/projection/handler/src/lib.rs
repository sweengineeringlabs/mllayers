//! Stateless dispatch handler for $d.
//!
//! ```compile_fail,E0603
//! use projection_handler::projection_service_handler::*;
//! ```

#![deny(unsafe_code)]

mod projection_service_handler;

pub use self::projection_service_handler::ProjectionServiceHandler;
