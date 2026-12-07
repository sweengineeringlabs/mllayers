//! Stateless dispatch handler for $d.
//!
//! ```compile_fail,E0603
//! use state_cache_handler::state_cache_service_handler::*;
//! ```

#![deny(unsafe_code)]

mod state_cache_service_handler;

pub use self::state_cache_service_handler::StateCacheServiceHandler;
