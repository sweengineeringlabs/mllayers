//! Stateless dispatch handler for $d.
//!
//! ```compile_fail,E0603
//! use regularization_handler::regularization_service_handler::*;
//! ```

#![deny(unsafe_code)]

mod regularization_service_handler;

pub use self::regularization_service_handler::RegularizationServiceHandler;
