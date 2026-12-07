# Testing Strategy: Swappable Architecture for Native Speed, Small Size, and Intelligence

## 1. Purpose

`mllayers` provides pure-Rust, swappable neural network and LLM building blocks (`AttentionBlock`, `KvCacheStrategy`, `Embedding`, `MemoryStore`, `Layer`). Unit tests alone only verify tensor shapes, backward-op wiring, and contract compliance; they do **not** prove intelligence, native throughput, or memory efficiency.

This document defines the end-to-end testing strategy across `mllayers`, `arch-trainer`, and `llmbench` to empirically measure **native speed**, **small footprint**, and **intelligence** across all swappable architectural combinations.

---

## 2. Verification Pyramid

| Level | Scope | Crate / Tool | What It Proves |
|---|---|---|---|
| **L1: Contract & Architecture** | `mllayer-api` traits, DTOs, `compile_fail` doctests | `cargo test -p mllayer-api`, `swartch` | Trait isolation, `&self` + `Request`/`Response` DTOs, Architecture 4.0 compliance |
| **L2: Primitive & Autograd** | `mllayer-std` layers, `BackwardOp`, `state_bytes`, `memory_bytes` | `cargo test -p mllayer-std` | Forward shapes, gradient propagation, byte accounting on synthetic tensors |
| **L3: Cross-Crate Composition** | `StdLayerSvc` + `arch-trainer` (`micro-agents compose`) | `cargo test`, `micro-agents compose` | Real assembly and token stepping across `mllayers`, `mlautograd`, `mloptim`, `mltraining` |
| **L4: E2E Pareto Ablation** | Training + inference benchmarks across swappable axes | `arch-trainer` + `llmbench` (`ParetoAnalyzer`) | Controlled measurements of speed (`tok/s`), size (bytes), and intelligence (loss / task pass rate) |

---

## 3. Swappable Combination Matrix

The 4 basic pairs (`{full-gqa + standard, gated-deltanet + recurrent} x {none, hash-engram}`) are only a baseline slice. Full end-to-end evaluation varies all swappable axes independently where compatible:

| Axis | Contract | Variants | Primary Hypothesis |
|---|---|---|---|
| **Attention Mixer** | `AttentionBlock` | `full-gqa`, `gated-deltanet`, hybrid (e.g. `3:1` deltanet:GQA) | `gated-deltanet` achieves $O(1)$ decode cost; hybrid preserves long-range exact recall |
| **State / KV Cache** | `KvCacheStrategy` | `standard` ($O(L)$), `recurrent` ($O(1)$ fixed state) | `recurrent` keeps `cache_state_bytes()` constant as sequence length $L$ grows |
| **External Memory** | `MemoryStore` | `none`, `hash-engram` ($O(1)$ host-RAM lookup) | `hash-engram` offloads static n-gram recall to host RAM with zero matmul FLOPs |
| **Embedding / Vocab** | `Embedding` | Dense (`151936`) vs pruned (`32768`, `16384`, `8192`) | Pruned vocab cuts `weight_bytes()` and LM-head matmul cost without hurting domain accuracy |
| **Adaptation** | `StdLayer::LoraLinear` | Full weights vs LoRA (`r = 4, 8, 16`) | LoRA isolates trainable parameters for fast domain specialization |
| **Prompt / Decoding** | `llmbench::PromptHarness` | `Raw`, `StructuredSystem`, `ScopedTool`, `MtpSpeculative` | Scoped/structured harnesses + speculative decoding boost intelligence and `tok/s` |

---

## 4. End-to-End Benchmark Protocol (L4)

For every evaluated configuration under identical hardware, `d_model`, `n_heads`, and training step budget:

1. **Train on a fixed corpus/task split:**
   - Record training and held-out validation cross-entropy loss (perplexity) and task accuracy (e.g., tool-call / code completion pass rate).
2. **Measure native inference speed across sequence lengths $L \in \{128, 512, 2048\}$:**
   - Record prefill latency (`ms`), decode latency (`ms/token`), and sustained throughput (`tokens/sec`).
   - Verify $O(1)$ vs $O(L)$ scaling between `gated-deltanet` + `recurrent` and `full-gqa` + `standard`.
3. **Measure memory footprint:**
   - Record parameter bytes (`embedding_weight_bytes()` + layer parameters), `cache_state_bytes()` at each $L$, and `memory_bytes()` for `HashEngramStore`.
4. **Compute the Pareto frontier in `llmbench`:**
   - Emit each run as a `BenchmarkObservation` into `llmbench` (`BenchmarkerSvc` / `ParetoAnalyzer`) to identify non-dominated architectures maximizing `(intelligence, tokens_per_sec)` while minimizing `memory_bytes`.

---

## 5. Acceptance Gates

- **L1/L2:** `cargo test --manifest-path scm/layers/Cargo.toml` passes with 0 warnings; `swartch` reports 0 package-local offences.
- **L3:** `arch-trainer` builds and executes `micro-agents compose` across all supported combinations without errors.
- **L4:** Every promoted architectural change includes reproducible `llmbench` Pareto observations showing no regression on the `(intelligence, speed, size)` frontier without an explicit tradeoff decision.
