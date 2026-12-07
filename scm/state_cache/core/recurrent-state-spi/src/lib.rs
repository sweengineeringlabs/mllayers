//! Constant-memory O(1) recurrent state SPI implementation.
//!
//! ```compile_fail,E0603
//! use recurrent_state_spi::spi::*;
//! ```
//! ```compile_fail,E0603
//! use recurrent_state_spi::spi::svc::*;
//! ```

mod spi;

pub use spi::SpiStateCacherSvc;
