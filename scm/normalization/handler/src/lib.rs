//! Stateless dispatch handler for $d.
//!
//! ```compile_fail,E0603
//! use normalization_handler::normalization_service_handler::*;
//! ```

#![deny(unsafe_code)]

mod normalization_service_handler;

pub use self::normalization_service_handler::NormalizationServiceHandler;
