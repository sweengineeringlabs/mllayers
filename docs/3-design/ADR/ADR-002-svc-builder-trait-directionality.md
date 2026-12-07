# ADR-002: Svc -> Builder -> DomainTrait Directionality

**Issue:** [swarch#368](https://github.com/sweengineeringlabs/swarch/issues/368)

## Status

Accepted

## Date

2026-12-07

## Context

Initially, `*Builder::build(self)` in `mllayers` returned `Result<impl *Svc, BuilderError>`, which forced `Std*Builder` and `Spi*Builder` to import `Std*Svc` / `Spi*Svc` (`Svc -> Builder -> Svc` cycle). In `swarch`'s Architecture 4.0 model, `Svc` knows `Builder`, while `Builder` constructs and returns the domain capability/spec (`DomainTrait`) without knowing `Svc`.

## Decision

Every `api` `*Builder::build(self)` returns `Result<impl <DomainTrait>, BuilderError>`, and every `std`/`spi` `*Builder` has zero imports from `svc/`. Application callers and `handler` crates route through `Std*Svc::<()>::builder(provider).build()?` to obtain `impl <DomainTrait>`.

## Comparison

| Aspect | `Builder -> Svc` | `Svc -> Builder -> DomainTrait` |
|--------|------------------|---------------------------------|
| Dependency graph | Cyclic (`Svc <-> Builder`) | Acyclic (`example -> handler -> Svc -> Builder -> DomainTrait`) |
| `swartch` audit | Conflicts with `PACKAGE_ERR_013` and `BUILDER_ERR_003` | 100% compliant (0 offences) |
| Runtime access | Blocked unless `*Svc` duplicates trait impl | Direct via returned `impl <DomainTrait>` |

## Rationale

1. **Matches `swarch` specification** — `Svc` is the construction factory, `Builder` assembles the capability, and `DomainTrait` is the runtime contract.
2. **Single trait implementation per package** — `Std*` / `Spi*` implements `DomainTrait` once (`PACKAGE_ERR_013`).

## Consequences

### Positive
- Clean acyclic dependency flow across all 11 domains.
- Zero `swartch` rule workarounds required.

### Negative
- Because `Std*` / `Spi*` structs are `pub(crate)` (`CORE_ERR_002`), external callers (`arch-trainer`, `handler`) pass their own `impl <DomainTrait>` to `Svc::builder(provider)` rather than constructing `Std*` directly.

### Mitigations
- Inline numerical and gradient `#[cfg(test)]` unit tests inside `src/std/` and `src/spi/` verify every `pub(crate)` algorithm directly.

## Alternatives Considered

### Implementing `DomainTrait` on `Std*Svc<()>`
Rejected because it violates `PACKAGE_ERR_013` (`one_implementation_per_api_trait`) and `BUILDER_ERR_003` (`builder_creates_no_capability`).

## Related

- [Architecture Overview](../architecture.md)
- [ADR-001: Package-per-Transformer-Role](ADR-001-package-per-transformer-role.md)
