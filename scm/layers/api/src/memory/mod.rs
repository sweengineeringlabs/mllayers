//! Memory theme contracts.
//!
//! ```compile_fail,E0603
//! use mllayer_api::memory::dto::*;
//! ```
//! ```compile_fail,E0603
//! use mllayer_api::memory::error::*;
//! ```
//! ```compile_fail,E0603
//! use mllayer_api::memory::traits::*;
//! ```

mod dto;
mod error;
mod traits;

pub use dto::{
    LookupMemoryStoreRequest, LookupMemoryStoreResponse, StoreMemoryStoreRequest,
    StoreMemoryStoreResponse,
};
pub use error::MemoryError;
pub use traits::MemoryStore;
