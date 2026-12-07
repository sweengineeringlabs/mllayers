//! Baseline no-op external memory store implementation.
//!
//! ```compile_fail,E0603
//! use no_memory_std::std::*;
//! ```
//! ```compile_fail,E0603
//! use no_memory_std::std::svc::*;
//! ```

mod std;

pub use std::StdMemorizerSvc;
