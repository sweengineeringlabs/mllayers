//! Standard TokenEmbedding implementation.
//!
//! ```compile_fail,E0603
//! use token_embedding_std::std::*;
//! ```
//! ```compile_fail,E0603
//! use token_embedding_std::std::svc::*;
//! ```

mod std;

pub use std::StdEmbedderSvc;
