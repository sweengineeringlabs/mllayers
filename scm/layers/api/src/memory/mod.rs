//! Memory theme contracts.
//!
//! ```compile_fail,E0603
//! use mllayer_api::memory::error::*;
//! ```
//! ```compile_fail,E0603
//! use mllayer_api::memory::traits::*;
//! ```

mod error;
mod traits;

pub use error::MemoryError;
pub use traits::MemoryStore;
