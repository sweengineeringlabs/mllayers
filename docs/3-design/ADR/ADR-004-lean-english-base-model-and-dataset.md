# ADR-004: Lean Base English Model Architecture and Pretraining Dataset

**Related Issue:** [mllayers#7](https://github.com/sweengineeringlabs/mllayers/issues/7)

## Status

Proposed

## Date

2026-12-07

## Context

To validate the 11-domain Architecture 4.0 `mllayers` stack end-to-end and establish a reusable Lean Base English Model for downstream domain specialization (`archcode`, `machineweb`, `llmops`, `rust_1_100`), we must standardize:
1. The default composed Transformer stack from `mllayers` packages, and
2. The English pretraining corpus used to train and benchmark the base model.

## Decision

1. **Base Model Stack (Pre-Norm Modern Transformer):**
   - **Embedding:** `token-embedding-std` (`embedding-api`)
   - **Positional:** `rope-std` (`positional-api`), ablated against `alibi-spi`
   - **Normalization:** `rms-norm-spi` (`normalization-api`), ablated against `layer-norm-std`
   - **FFN:** `swiglu-std` (`ffn-api`), ablated against `moe-spi`
   - **Regularization:** `dropout-std` (`regularization-api`)
   - **Attention + State + Memory (two primary baselines):**
     - **Dense GQA:** `full-gqa-std` + `standard-kv-std` + `softmax-spi` + `no-memory-std`
     - **Linear O(1) State:** `gated-deltanet-spi` + `recurrent-state-spi` + `hash-engram-spi`
2. **Pretraining Dataset:**
   - **Primary Base Corpus:** **`FineWeb-Edu`** (`HuggingFaceFW/fineweb-edu`, `sample-10BT` subset) for the Lean Base English Model.
   - **Fast Smoke / Perplexity Gate:** **`WikiText-2`** (~11 MB) for rapid CI/local verification of forward/backward passes and component swaps.

## Comparison

| Aspect | Raw Web (`OpenWebText` / C4) | `TinyStories` | `FineWeb-Edu` (`sample-10BT`) |
|--------|------------------------------|---------------|-------------------------------|
| Signal-to-noise | Moderate (web boilerplate) | High grammar, narrow domain | High educational/factual prose |
| Suitability for lean base | Needs more tokens | Too narrow for general base | Optimal tokens-to-quality ratio |
| Scalability | Static dump | ~470M tokens | Streamable / sliceable (50M–10B tokens) |

## Rationale

1. **`FineWeb-Edu` maximizes quality per token** — Educational, deduplicated English prose trains compact models (12M smoke → 85M–125M lean base) faster and transfers cleanly to downstream technical/code fine-tunes.
2. **Pre-Norm RoPE + RMSNorm + SwiGLU** — Matches modern open-weight baselines (Llama/Qwen3) while keeping every axis swappable via `mllayers` `std`/`spi` packages.

## Consequences

### Positive
- Establishes a single reproducible English base model and benchmark (`WikiText-2` smoke + `FineWeb-Edu` base).
- Exercises all 11 `mllayers` domains in real training and perplexity evaluation.

### Negative
- Requires downloading/streaming `FineWeb-Edu` shards into `arch-trainer/datasets/english_base/` and wiring a full Rust token-training loop in `arch-trainer`.

### Mitigations
- Gate every training/architecture change on `WikiText-2` (~11 MB) first before running larger `FineWeb-Edu` slices.

## Alternatives Considered

### `TinyStories` as primary base corpus
Rejected as the sole base corpus because its children's-story vocabulary is too narrow for downstream engineering and reasoning models.

### `OpenWebText` / raw CommonCrawl
Rejected because unfiltered web text requires significantly more tokens and compute for small/lean models to converge cleanly.

## Related

- [Architecture Overview](../architecture.md)
- [Testing Strategy](../../5-testing/strategy.md)
- [ADR-001: Package-per-Transformer-Role](ADR-001-package-per-transformer-role.md)
