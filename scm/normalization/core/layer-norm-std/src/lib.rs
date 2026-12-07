//! Standard LayerNorm implementation.
//!
//! ```compile_fail,E0603
//! use layer_norm_std::std::*;
//! ```
//! ```compile_fail,E0603
//! use layer_norm_std::std::svc::*;
//! ```

mod std;

pub use std::StdNormalizerSvc;
