//! State-cache theme contracts.
//!
//! ```compile_fail,E0603
//! use mllayer_api::state_cache::dto::*;
//! ```
//! ```compile_fail,E0603
//! use mllayer_api::state_cache::error::*;
//! ```
//! ```compile_fail,E0603
//! use mllayer_api::state_cache::traits::*;
//! ```

mod dto;
mod error;
mod traits;

pub use dto::{
    AttendKvCacheStrategyRequest, AttendKvCacheStrategyResponse, PushKvCacheStrategyRequest,
    PushKvCacheStrategyResponse,
};
pub use error::StateCacheError;
pub use traits::KvCacheStrategy;
