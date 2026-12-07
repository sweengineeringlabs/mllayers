//! BatchNorm1d SPI implementation.
//!
//! ```compile_fail,E0603
//! use rms_norm_spi::spi::*;
//! ```
//! ```compile_fail,E0603
//! use rms_norm_spi::spi::svc::*;
//! ```

mod spi;

pub use spi::SpiNormalizerSvc;
