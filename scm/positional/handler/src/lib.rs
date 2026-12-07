//! Stateless dispatch handler for `PositionalEncoding`.
//!
//! ```compile_fail,E0603
//! use positional_handler::positional_service_handler::*;
//! ```

#![deny(unsafe_code)]

mod positional_service_handler;

pub use self::positional_service_handler::PositionalServiceHandler;
