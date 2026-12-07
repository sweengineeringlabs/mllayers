//! Stateless dispatch handler for $d.
//!
//! ```compile_fail,E0603
//! use memory_handler::memory_service_handler::*;
//! ```

#![deny(unsafe_code)]

mod memory_service_handler;

pub use self::memory_service_handler::MemoryServiceHandler;
