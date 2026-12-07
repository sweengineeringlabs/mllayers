//! State cache theme contracts.
//!
//! ```compile_fail,E0603
//! use mllayers_api::state_cache::error::*;
//! ```
//! ```compile_fail,E0603
//! use mllayers_api::state_cache::traits::*;
//! ```

mod error;
mod traits;

pub use error::StateCacheError;
pub use traits::KvCacheStrategy;
