//! Hashed Engram external memory store SPI implementation.
//!
//! ```compile_fail,E0603
//! use hash_engram_spi::spi::*;
//! ```
//! ```compile_fail,E0603
//! use hash_engram_spi::spi::svc::*;
//! ```

mod spi;

pub use spi::SpiMemorizerSvc;
