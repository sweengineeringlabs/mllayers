//! External memory store contracts for `mllayers`.
//!
//! ```compile_fail,E0603
//! use memory_api::builder::*;
//! ```
//! ```compile_fail,E0603
//! use memory_api::dto::*;
//! ```
//! ```compile_fail,E0603
//! use memory_api::error::*;
//! ```
//! ```compile_fail,E0603
//! use memory_api::traits::*;
//! ```

mod builder;
mod dto;
mod error;
mod traits;

pub use builder::{BuilderError, MemorizerBuilder};
pub use dto::{
    LookupMemoryStoreRequest, LookupMemoryStoreResponse, StoreMemoryStoreRequest,
    StoreMemoryStoreResponse,
};
pub use error::memory_error::MemoryError;
pub use traits::memory_store::MemoryStore;
pub use traits::memorizer_svc::MemorizerSvc;
