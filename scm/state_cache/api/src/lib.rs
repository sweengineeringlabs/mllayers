//! State-cache contracts for `mllayers`.
//!
//! ```compile_fail,E0603
//! use state_cache_api::builder::*;
//! ```
//! ```compile_fail,E0603
//! use state_cache_api::dto::*;
//! ```
//! ```compile_fail,E0603
//! use state_cache_api::error::*;
//! ```
//! ```compile_fail,E0603
//! use state_cache_api::traits::*;
//! ```

mod builder;
mod dto;
mod error;
mod traits;

pub use builder::{BuilderError, StateCacherBuilder};
pub use dto::{
    AttendKvCacheStrategyRequest, AttendKvCacheStrategyResponse, PushKvCacheStrategyRequest,
    PushKvCacheStrategyResponse,
};
pub use error::state_cache_error::StateCacheError;
pub use traits::kv_cache_strategy::KvCacheStrategy;
pub use traits::state_cacher_svc::StateCacherSvc;
