//! Conv1d SPI projection implementation.
//!
//! ```compile_fail,E0603
//! use conv1d_spi::spi::*;
//! ```
//! ```compile_fail,E0603
//! use conv1d_spi::spi::svc::*;
//! ```

mod spi;

pub use spi::SpiProjectorSvc;
