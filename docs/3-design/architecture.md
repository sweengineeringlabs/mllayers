# `mllayers` Architecture (Architecture 4.0)

## Overview

`mllayers` is an **Architecture 4.0** multi-domain Cargo workspace collection in Rust (`scm/<domain>/`), splitting every Transformer role into an independent, swappable domain package (`api` + `core/*-std` + `core/*-spi` + `handler` + `examples/basic`).

Autograd support is provided by `mlautograd`: each differentiable operation records its `BackwardOp` on the thread-local tape when `tape::is_recording()` is active.

## Architectural Principles

1. **Package-per-Transformer-Role (Zero `Std*` Enum Multiplexers):**
   Swappability happens at the Cargo package level (`*-std` default vs. `*-spi` alternatives), never via sum-type `enum` dispatch inside one crate.
2. **Strict Directionality (`example → handler → svc → builder → DomainTrait`):**
   - `api` defines the domain trait, request/response DTOs, error enum, `*Svc` factory trait, and `*Builder` type-state trait (`build(self) -> Result<impl DomainTrait, BuilderError>`).
   - `core/*-std` and `core/*-spi` implement the domain trait once on a `pub(crate)` struct and expose only `Std*Svc` / `Spi*Svc`.
   - `Builder` has **zero** knowledge of `Svc` (`Svc -> Builder -> DomainTrait`).
   - `handler` routes stateless domain dispatch through `Std*Svc::<()>::builder(provider).build()?`.
   - `examples/basic` depends **only** on its domain's `handler` crate.
3. **Zero Cross-Domain Path Dependencies:**
   Domain workspaces (`scm/<domain>/Cargo.toml`) are self-contained (`PACKAGE_ERR_009`, `DOMAIN_ERR_004`). Application-level composition (e.g., `arch-trainer`) composes the independent domain `Svc` / `Builder` contracts across domains.

## Domain Topology (11 Domains)

```mermaid
flowchart LR
    Ex["examples/basic (example)"] --> H["handler"]
    H --> Svc["core/*-std | core/*-spi (*Svc)"]
    Svc --> Bld["*Builder"]
    Bld --> Trait["api (*Trait + DTOs + Error)"]
```

| Domain (`scm/<domain>/`) | `api` Crate & Trait | `std` Crate (Default) | `spi` Crates (Swappable) | `handler` & `example` |
|---|---|---|---|---|
| `activation` | `activation-api` (`Activation`, `ActivatorSvc`, `ActivatorBuilder`) | `silu-std` | `gelu-spi`, `relu-spi`, `sigmoid-spi`, `tanh-spi`, `softmax-spi` | `activation-handler`, `swarch-activation-basic-example` |
| `regularization` | `regularization-api` (`Regularizer`, `RegularizerSvc`, `RegularizerBuilder`) | `dropout-std` | — | `regularization-handler`, `swarch-regularization-basic-example` |
| `normalization` | `normalization-api` (`Norm`, `NormalizerSvc`, `NormalizerBuilder`) | `layer-norm-std` | `batch-norm1d-spi`, `rms-norm-spi` | `normalization-handler`, `swarch-normalization-basic-example` |
| `projection` | `projection-api` (`Projection`, `ProjectorSvc`, `ProjectorBuilder`) | `linear-std` | `conv1d-spi`, `lora-linear-spi` | `projection-handler`, `swarch-projection-basic-example` |
| `state_cache` | `state-cache-api` (`KvCacheStrategy`, `StateCacherSvc`, `StateCacherBuilder`) | `standard-kv-std` | `recurrent-state-spi` | `state_cache-handler`, `swarch-state_cache-basic-example` |
| `memory` | `memory-api` (`MemoryStore`, `MemorizerSvc`, `MemorizerBuilder`) | `no-memory-std` | `hash-engram-spi` | `memory-handler`, `swarch-memory-basic-example` |
| `embedding` | `embedding-api` (`Embedding`, `EmbedderSvc`, `EmbedderBuilder`) | `token-embedding-std` | — | `embedding-handler`, `swarch-embedding-basic-example` |
| `attention` | `attention-api` (`AttentionBlock`, `AttenderSvc`, `AttenderBuilder`) | `full-gqa-std` | `gated-deltanet-spi` | `attention-handler`, `swarch-attention-basic-example` |
| `positional` | `positional-api` (`PositionalEncoding`, `PositionerSvc`, `PositionerBuilder`) | `rope-std` | `alibi-spi` | `positional-handler`, `swarch-positional-basic-example` |
| `ffn` | `ffn-api` (`FfnBlock`, `FeedForwarderSvc`, `FeedForwarderBuilder`) | `swiglu-std` | `moe-spi` | `ffn-handler`, `swarch-ffn-basic-example` |
| `layers` | `mllayer-api` (`Layer`, `LayerSvc`, `LayerBuilder`) | `layers-std` | — | `layers-handler`, `swarch-layers-basic-example` |

## Verification Gates

1. **Architectural Audit (`swartch`):**
   Every `core/*`, `handler`, and `examples/basic` package passes `swartch --vocabulary config/vocabulary.toml` with **0 offences**.
2. **Test Suite (`cargo test`):**
   Each domain workspace (`scm/<domain>/Cargo.toml`) compiles with `#![deny(warnings)]` and passes:
   - `api`: contract tests + `compile_fail` doctests
   - `std` / `spi`: numerical/gradient unit tests (`#[cfg(test)]`), E2E tests, integration tests (`spi`), and `compile_fail` doctests
   - `handler` / `examples/basic`: handler contract tests, example integration tests, and executable binary runs
3. **Open Decoupling Work:**
   - [mllayers#10](https://github.com/sweengineeringlabs/mllayers/issues/10): decouple inline `Proj`, `KvState`/`RecurrentState`, and softmax inside `attention` into `spi` composition over `projection-api`, `state-cache-api`, and `activation-api`.
