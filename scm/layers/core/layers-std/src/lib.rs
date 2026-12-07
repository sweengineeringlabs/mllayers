//! Standard pure-Rust implementations of `mllayer-api` layer contracts.
//!
//! ```compile_fail,E0603
//! use mllayer_std::std::*;
//! ```
//! ```compile_fail,E0603
//! use mllayer_std::std::svc::*;
//! ```

mod std;

pub use std::StdLayerSvc;
