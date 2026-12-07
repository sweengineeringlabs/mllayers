# `mllayers` Architecture

**Tracking:** [mllayers#7](https://github.com/sweengineeringlabs/mllayers/issues/7), [mllayers#8](https://github.com/sweengineeringlabs/mllayers/issues/8), [mllayers#9](https://github.com/sweengineeringlabs/mllayers/issues/9), [mllayers#10](https://github.com/sweengineeringlabs/mllayers/issues/10)

## Overview

`mllayers` is an **Architecture 4.0** multi-domain Cargo workspace collection in Rust (`scm/<domain>/`). Every Transformer role is broken into an independent, swappable domain package (`api` + `core/*-std` + `core/*-spi` + `handler` + `examples/basic`) across **11** domains (`activation`, `regularization`, `normalization`, `projection`, `state_cache`, `memory`, `embedding`, `attention`, `positional`, `ffn`, `layers`).

Differentiable operations integrate with `mlautograd`: forward passes record `BackwardOp` entries on the thread-local tape when `tape::is_recording()` is active.

## Stakeholders & Concerns

> Per ISO/IEC/IEEE 42010:2022

| Stakeholder | Concerns |
|-------------|----------|
| Consumers (`arch-trainer`, `mltraining`, `mloptim`) | Independent package-level swappability (`*-std` vs. `*-spi`), stable `api` trait contracts, zero cross-domain coupling |
| Maintainers | Zero `Std*` enum multiplexers, strict `example -> handler -> svc -> builder -> DomainTrait` directionality, `swartch` compliance (0 offences) |
| Library end users | Executable `examples/basic` demonstrations per domain, clear `handler` dispatch, verified numerical and gradient behavior |

## Component Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                      examples/basic (example)                           │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │  bin/main.rs -> demo::run() -> <Domain>ServiceHandler             │  │
│  └───────────────────────────────────────────────────────────────────┘  │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ depends only on handler
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        handler (<domain>-handler)                       │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │  Stateless dispatch: Std*Svc::<()>::builder(provider).build()?    │  │
│  └───────────────────────────────────────────────────────────────────┘  │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                 ┌───────────────────┴───────────────────┐
                 ▼                                       ▼
┌─────────────────────────────────┐   ┌───────────────────────────────────┐
│        Core std (*-std)         │   │         Core spi (*-spi)          │
│  ┌───────────────────────────┐  │   │  ┌─────────────────────────────┐  │
│  │ Std*Svc -> Std*Builder    │  │   │  │ Spi*Svc -> Spi*Builder      │  │
│  │ pub(crate) Std* impl Trait│  │   │  │ pub(crate) Spi* impl Trait  │  │
│  └───────────────────────────┘  │   │  └─────────────────────────────┘  │
└────────────────┬────────────────┘   └─────────────────┬─────────────────┘
                 │                                      │
                 └───────────────────┬──────────────────┘
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                          API (<domain>-api)                             │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │  Domain Trait | *Svc | *Builder | Request/Response DTOs | Error   │  │
│  └───────────────────────────────────────────────────────────────────┘  │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
                               mlautograd
```

## Layer Responsibilities

### API (`scm/<domain>/api`)

**Purpose:** Pure contract surface for each Transformer role.

**Contains:**
- Domain capability trait (`Activation`, `Regularizer`, `Norm`, `Projection`, `KvCacheStrategy`, `MemoryStore`, `Embedding`, `AttentionBlock`, `PositionalEncoding`, `FfnBlock`, `Layer`)
- Factory (`*Svc`) and type-state builder (`*Builder`, `build(self) -> Result<impl DomainTrait, BuilderError>`)
- Request/Response DTOs, error enums, and `compile_fail` doctests + contract tests

**Dependencies:** `mlautograd`, `thiserror` (zero cross-domain `path` dependencies)

### Core (`scm/<domain>/core/*-std` and `core/*-spi`)

**Purpose:** 1:1 pure-Rust (`std`) and swappable (`spi`) implementations of the domain trait (zero `Std*` enum multiplexers).

**Contains:**
- `pub(crate)` implementation struct implementing the domain trait once
- `*Builder` (no knowledge of `*Svc`) returning `Result<impl DomainTrait, BuilderError>`
- `*Svc` facade returning `*Builder`
- Inline numerical/gradient `#[cfg(test)]` unit tests, E2E tests (`tests/*_e2e_test.rs`), and integration tests (`tests/*_int_test.rs` for `spi`)

**Dependencies:** Own domain `api`, `mlautograd` (plus `rand` in `dropout-std`)

### Handler (`scm/<domain>/handler`)

**Purpose:** Stateless dispatch gateway between `examples`/`bin` and domain services.

**Contains:**
- `<Domain>ServiceHandler` routing through `Std*Svc::<()>::builder(provider).build()?`
- Contract tests (`tests/*_service_handler_test.rs`)

**Dependencies:** Own domain `api` and `core/*-std`

### Examples (`scm/<domain>/examples/basic`)

**Purpose:** Executable domain demonstrations (`swarch-<domain>-basic-example`).

**Contains:**
- `bin/main.rs` (single-call entrypoint to `demo::run()`) and `bin/demo.rs`
- Example integration test (`tests/swarch-<domain>-basic-example_test.rs`)

**Dependencies:** Own domain `handler` only (`EXAMPLE_ERR_002`)

### 11-Domain Package Inventory

| Domain (`scm/<domain>/`) | `api` Crate | `std` Crate (Default) | `spi` Crates (Swappable) | `handler` & `example` |
|---|---|---|---|---|
| `activation` | `activation-api` | `silu-std` | `gelu-spi`, `relu-spi`, `sigmoid-spi`, `tanh-spi`, `softmax-spi` | `activation-handler`, `swarch-activation-basic-example` |
| `regularization` | `regularization-api` | `dropout-std` | — | `regularization-handler`, `swarch-regularization-basic-example` |
| `normalization` | `normalization-api` | `layer-norm-std` | `batch-norm1d-spi`, `rms-norm-spi` | `normalization-handler`, `swarch-normalization-basic-example` |
| `projection` | `projection-api` | `linear-std` | `conv1d-spi`, `lora-linear-spi` | `projection-handler`, `swarch-projection-basic-example` |
| `state_cache` | `state-cache-api` | `standard-kv-std` | `recurrent-state-spi` | `state_cache-handler`, `swarch-state_cache-basic-example` |
| `memory` | `memory-api` | `no-memory-std` | `hash-engram-spi` | `memory-handler`, `swarch-memory-basic-example` |
| `embedding` | `embedding-api` | `token-embedding-std` | — | `embedding-handler`, `swarch-embedding-basic-example` |
| `attention` | `attention-api` | `full-gqa-std` | `gated-deltanet-spi` | `attention-handler`, `swarch-attention-basic-example` |
| `positional` | `positional-api` | `rope-std` | `alibi-spi` | `positional-handler`, `swarch-positional-basic-example` |
| `ffn` | `ffn-api` | `swiglu-std` | `moe-spi` | `ffn-handler`, `swarch-ffn-basic-example` |
| `layers` | `mllayer-api` | `layers-std` | — | `layers-handler`, `swarch-layers-basic-example` |

## Data Flow

```
┌──────────┐    ┌───────────┐    ┌───────────┐    ┌──────────────┐    ┌─────────────┐
│  Caller  │───▶│  Example  │───▶│  Handler  │───▶│  *Svc / *Bld │───▶│ DomainTrait │
└──────────┘    └───────────┘    └───────────┘    └──────────────┘    └─────────────┘
                                                                             │
                                                                             ▼
                                                                       ┌───────────┐
                                                                       │mlautograd │
                                                                       └───────────┘
```

## Design Decisions

- **Package-level swappability over sum-type enums:** Enum multiplexers (`Std*`) inside a single crate were eliminated in favor of separate `*-std` and `*-spi` crates ([mllayers#7](https://github.com/sweengineeringlabs/mllayers/issues/7)).
- **`Svc -> Builder -> DomainTrait` directionality:** `*Builder::build()` returns `Result<impl DomainTrait, BuilderError>`, keeping `*Builder` decoupled from `*Svc`.
- **Self-contained domain workspaces:** Each `scm/<domain>/Cargo.toml` avoids cross-domain `path` dependencies (`PACKAGE_ERR_009`, `DOMAIN_ERR_004`); application-level composition happens in downstream consumers (`arch-trainer`).
- **Pending decoupling:** [mllayers#10](https://github.com/sweengineeringlabs/mllayers/issues/10) tracks extracting inline `Proj`, `KvState`/`RecurrentState`, and softmax inside `attention` into `spi` composition.

## Integration Points

| System | Integration | Notes |
|--------|-------------|-------|
| `mlautograd` (`v0.2.1`) | Tensor ops, `BackwardOp`, `tape::record_op` | Shared tensor and autograd runtime |
| `arch-trainer` | Git `main` dependencies in `micro-agents compose` | Composes `layers`, `attention`, `state_cache`, `embedding`, `memory` |
| `swartch` | `swartch --vocabulary config/vocabulary.toml` | Enforces 0 offences across all 47 `core/*`, `handler`, `example` packages |

## See Also

- [Testing Strategy](../5-testing/strategy.md)
- [Vocabulary Configuration](../../config/vocabulary.toml)
