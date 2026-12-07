//! LoRA Linear SPI projection implementation.
//!
//! ```compile_fail,E0603
//! use lora_linear_spi::spi::*;
//! ```
//! ```compile_fail,E0603
//! use lora_linear_spi::spi::svc::*;
//! ```

mod spi;

pub use spi::SpiProjectorSvc;
