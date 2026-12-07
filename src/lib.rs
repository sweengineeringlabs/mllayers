//! Pure-Rust neural network layers and swappable LLM architecture components.
//!
//! ```compile_fail,E0603
//! use mllayers::api::*;
//! ```
//! ```compile_fail,E0603
//! use mllayers::core::*;
//! ```

mod api;
mod core;

pub use api::{
    AttentionBlock, BatchNorm1d, BatchNorm1dBackward, BatchNorm1dBuilder, Conv1d, Conv1dBuilder,
    Dropout, Embedding, FullGqaAttention, GatedDeltaNet, Gelu, HashEngramStore, KvCacheStrategy,
    Layer, LayerError, LayerNorm, Linear, LoraLinear, MemoryStore, NoMemoryStore,
    RecurrentFixedState, Relu, Sequential, Sigmoid, Silu, StandardKvCache, Tanh, TokenEmbedding,
    Validator,
};
