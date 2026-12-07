//! BatchNorm1d SPI implementation.
//!
//! ```compile_fail,E0603
//! use batch_norm1d_spi::spi::*;
//! ```
//! ```compile_fail,E0603
//! use batch_norm1d_spi::spi::svc::*;
//! ```

mod spi;

pub use spi::SpiNormalizerSvc;
