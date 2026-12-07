//! Stateless dispatch handler for `activation`.
//!
//! ```compile_fail,E0603
//! use activation_handler::activation_service_handler::*;
//! ```

#![deny(unsafe_code)]

mod activation_service_handler;

pub use self::activation_service_handler::ActivationServiceHandler;
