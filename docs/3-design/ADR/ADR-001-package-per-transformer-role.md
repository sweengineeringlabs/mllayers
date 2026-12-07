# ADR-001: Package-per-Transformer-Role Over Enum Multiplexers

**Issue:** [mllayers#7](https://github.com/sweengineeringlabs/mllayers/issues/7)

## Status

Accepted

## Date

2026-12-07

## Context

In the initial Architecture 4.0 retrofit, `mllayer-std` grouped alternative implementations inside `pub(crate)` `Std*` enum multiplexers (`StdAttentionBlock`, `StdKvCacheStrategy`, `StdMemoryStore`, `StdLayer`). Themes inside a single `api` crate cannot be swapped independently at the Cargo dependency level, and `ENUM_ERR_001` in `swartch` did not flag trait implementations on enums (`swarch#367`).

## Decision

Split every Transformer role into its own independent domain package under `scm/<domain>/` (`api` + `core/*-std` + `core/*-spi` + `handler` + `examples/basic`), without redundant `ml*` prefixes on the new domain crates:
`activation`, `regularization`, `normalization`, `projection`, `state_cache`, `memory`, `embedding`, `attention`, `positional`, `ffn`, and `layers`.

## Comparison

| Aspect | `Std*` Enum Multiplexer | Package-per-Role (`std` / `spi`) |
|--------|-------------------------|----------------------------------|
| Dependency swapping | Impossible without editing `layers-std` | Swap `Cargo.toml` crate (`silu-std` ↔ `gelu-spi`) |
| Architecture 4.0 compliance | Relies on `ENUM_ERR_001` gap | 1:1 struct per `std`/`spi` crate, 0 `swartch` offences |
| Extensibility | Requires modifying central enum | Add standalone `*-spi` crate |

## Rationale

1. **Package-level swappability** — Packages (`api` + `std` + `spi`), not themes or enum variants, are the unit of swappability in Architecture 4.0.
2. **Eliminates `match self` dispatch** — Each `std` and `spi` crate implements exactly one variant of its domain contract.

## Consequences

### Positive
- Every Transformer component (`softmax-spi`, `rms-norm-spi`, `rope-std`, `alibi-spi`, `swiglu-std`, `moe-spi`, `full-gqa-std`, `gated-deltanet-spi`, etc.) is independently swappable and testable.
- All 47 `core/*`, `handler`, and `examples/basic` packages pass `swartch` with 0 offences.

### Negative
- Increases the number of Cargo workspaces (`11` domain workspaces under `scm/`).

### Mitigations
- Each `scm/<domain>/Cargo.toml` is a self-contained workspace with shared lint configuration (`warnings = "deny"`, `unwrap_used = "deny"`).

## Alternatives Considered

### Theme-per-role inside `mllayer-api`
Rejected because themes inside a single crate are compiled together and cannot be swapped independently via `Cargo.toml`.

### Single `Std*` enum dispatcher in `layers-std`
Rejected because it violates 1:1 `std`/`spi` separation and prevents adding new `*-spi` implementations without modifying `layers-std`.

## Related

- [Architecture Overview](../architecture.md)
- [ADR-002: Svc -> Builder -> DomainTrait Directionality](ADR-002-svc-builder-trait-directionality.md)
