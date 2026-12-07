# ADR-003: Self-Contained Domain Workspaces Without Cross-Domain Path Dependencies

**Issues:** [mllayers#7](https://github.com/sweengineeringlabs/mllayers/issues/7), [mllayers#10](https://github.com/sweengineeringlabs/mllayers/issues/10)

## Status

Accepted

## Date

2026-12-07

## Context

In Architecture 4.0, `swartch` enforces `PACKAGE_ERR_009` (`no_path_dependency` across external packages) and `DOMAIN_ERR_004` (`std_depends_on_its_own_domain_only`). Having `mllayer-api` or `layers-std` depend on the other role `api` crates by `path = "../../..."` violated both rules.

## Decision

Each of the 11 domains under `scm/<domain>/` is a self-contained Cargo workspace (`scm/<domain>/Cargo.toml`) with zero cross-domain `path` dependencies. Cross-domain composition is performed either:
1. At the application layer (`arch-trainer` / `micro-agents compose`), or
2. In dedicated `spi` composition crates referencing other domain `api` crates via git (`DOMAIN_ERR_003`), tracked in [mllayers#10](https://github.com/sweengineeringlabs/mllayers/issues/10).

## Comparison

| Aspect | Cross-Domain `path` Deps in `layers` | Self-Contained Domain Workspaces |
|--------|--------------------------------------|----------------------------------|
| `swartch` compliance | Fails `PACKAGE_ERR_009` & `DOMAIN_ERR_004` | 0 offences across all 11 domains |
| Repo portability | Coupled directory layout | Any domain can be extracted to its own repo cleanly |
| Build isolation | Rebuilds all domains together | Each `scm/<domain>/Cargo.toml` tests independently |

## Rationale

1. **True domain independence** — Each domain builds, tests, and audits in isolation.
2. **Future repo extraction** — Non-layer subsystems (`state_cache`, `memory`, `positional`, `ffn`) can be moved to standalone repositories without refactoring.

## Consequences

### Positive
- Independent `cargo test` and `swartch` runs per domain.
- Zero `PACKAGE_ERR_009` or `DOMAIN_ERR_004` offences.

### Negative
- Cross-domain `spi` crates (such as decoupling `attention` internals in `mllayers#10`) must reference `*-api` via git rather than local `path`.

### Mitigations
- Application-level integration in `arch-trainer` (`Cargo.toml` git dependencies) validates multi-domain composition end-to-end.

## Alternatives Considered

### Monorepo root `Cargo.toml` with cross-domain `path` dependencies
Rejected because `PACKAGE_ERR_009` and `DOMAIN_ERR_004` forbid cross-domain `path` dependencies and `std` external-domain dependencies.

## Related

- [Architecture Overview](../architecture.md)
- [Testing Strategy](../../5-testing/strategy.md)
