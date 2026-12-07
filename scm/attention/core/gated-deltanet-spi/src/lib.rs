//! Gated DeltaNet linear attention SPI implementation.
//!
//! ```compile_fail,E0603
//! use gated_deltanet_spi::spi::*;
//! ```
//! ```compile_fail,E0603
//! use gated_deltanet_spi::spi::svc::*;
//! ```

mod spi;

pub use spi::SpiAttenderSvc;
