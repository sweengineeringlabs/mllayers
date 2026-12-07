//! Stateless dispatch handler for $d.
//!
//! ```compile_fail,E0603
//! use ffn_handler::ffn_service_handler::*;
//! ```

#![deny(unsafe_code)]

mod ffn_service_handler;

pub use self::ffn_service_handler::FfnServiceHandler;
