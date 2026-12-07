//! Stateless dispatch handler for $d.
//!
//! ```compile_fail,E0603
//! use embedding_handler::embedding_service_handler::*;
//! ```

#![deny(unsafe_code)]

mod embedding_service_handler;

pub use self::embedding_service_handler::EmbeddingServiceHandler;
