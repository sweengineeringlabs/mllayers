//! Standard O(L) KV-cache implementation.
//!
//! ```compile_fail,E0603
//! use standard_kv_std::std::*;
//! ```
//! ```compile_fail,E0603
//! use standard_kv_std::std::svc::*;
//! ```

mod std;

pub use std::StdStateCacherSvc;
