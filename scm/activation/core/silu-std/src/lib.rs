//! Standard SiLU activation implementation.
//!
//! ```compile_fail,E0603
//! use silu_std::std::*;
//! ```
//! ```compile_fail,E0603
//! use silu_std::std::svc::*;
//! ```

mod std;

pub use std::StdActivatorSvc;
