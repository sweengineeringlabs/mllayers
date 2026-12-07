//! Stateless dispatch handler for $d.
//!
//! ```compile_fail,E0603
//! use attention_handler::attention_service_handler::*;
//! ```

#![deny(unsafe_code)]

mod attention_service_handler;

pub use self::attention_service_handler::AttentionServiceHandler;
