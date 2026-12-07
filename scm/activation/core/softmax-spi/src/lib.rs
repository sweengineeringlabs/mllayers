//! GELU activation SPI implementation.
//!
//! ```compile_fail,E0603
//! use softmax_spi::spi::*;
//! ```
//! ```compile_fail,E0603
//! use softmax_spi::spi::svc::*;
//! ```

mod spi;

pub use spi::SpiActivatorSvc;
