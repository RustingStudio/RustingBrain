# RustingBrain 6.0 "Kaze" Update — Program Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. This document is the program-level plan: it fixes the design, the interfaces, the math, the tests and the gates for every phase. Before a phase starts, write its bite-sized TDD plan to `docs/superpowers/plans/YYYY-MM-DD-kaze-phase-N-<name>.md` from the phase section here, then execute that.

**Goal:** Give RustingBrain every layer, loss, optimizer and decode path needed to train and serve Kaze-T-v0.2, a 567M-parameter (260M active) hybrid of Gated DeltaNet and multi-head latent attention with a 16-expert MoE and a multi-token-prediction head, on one RTX 3060 12 GB.

**Architecture:** A per-layer sequence-mixer enum replaces the hard-wired attention in `TransformerBlock`; two new mixers (MLA, Gated DeltaNet) land as hand-written CPU forward/backward references first and CUDA kernels second, with parity tests between them. An MTP head adds a second loss path and self-speculative decoding; Muon joins the optimizer enum. Everything breaking ships together as 6.0.0.

**Tech Stack:** Rust 1.88, edition 2024, `cudarc 0.19.3` (nvrtc, cuBLAS, f16), CUDA C kernels compiled at run time, BF16 mixed precision. No new dependencies.

**Spec:** `../RustingLLM/docs/KAZE_T_V0.2.md` (section 1 holds the source proposal and the model card this update serves). Read it together with this file.

> **Status (2026-11-29): this is the framework plan for Kaze-T-v0.2.** The owner chose a dense model for Kaze-T-v0.1, which RustingBrain 5.0 can already train. v0.1 needs one thing from this plan: **Phase 7 (residual scales, for ProRes), built first and alone against the 5.0 block and released as 5.1.0** (additive, not breaking). Everything else here is scheduled for v0.2. Nothing is dropped for its cost; it is later. It can be built while v0.1 trains, apart from device tests and benchmarks, which need the GPU.

## Global Constraints

- No autograd and no N-D tensor: `Matrix` stays 2-D row-major `f32`. Every new layer is a hand-written forward and backward.
- Parity before speed (roadmap ground rule): each new operation lands as a CPU reference with a finite-difference gradient test, then as a CUDA kernel with a test against the CPU reference. No kernel is optimized before `nsys`/`profile_step` shows it matters.
- Device tests follow the existing convention: name ends in `_or_skips_without_device`, body starts with `cuda_or_skip()`.
- Finite-difference tests follow the pattern of `attention::tests::backward_matches_finite_differences` (sum-of-outputs loss, central difference, `epsilon = 1e-3`, tolerance `2e-2` absolute).
- Mixed precision rule: BF16 for activations and GEMM operands, FP32 master weights, optimizer state, losses, and every recurrent state or triangular solve.
- Old checkpoints must keep loading: every new `TransformerConfig` field is `#[serde(default)]`, and a config with no new field set must build the same model, bit for bit, as 5.0.0.
- Breaking changes are allowed in this update and only in this update: the crate version goes 5.0.0 to 6.0.0, and every public enum or config struct touched gains `#[non_exhaustive]` so the next addition is not breaking.
- No new crate dependencies. No Python in the training path.
- Evidence goes to `docs/baseline.md` (throughput, VRAM, loss checks) with the commit hash, as existing entries do. Every phase ends with a `CHANGELOG.md` entry.
- Target hardware: RTX 3060 12 GB (28 SMs, about 25 TFLOP/s BF16 peak). Peak VRAM budget for a Kaze-T training step: 10.5 GiB.
- Commits happen per task, on a feature branch, when the user approves them at execution time.

---

## 1. Why this update exists

The RustingLLM project wants to train a new model, Kaze-T-v0.2. Its architecture uses four things RustingBrain 5.0.0 does not have, and one thing it has but has never run at this shape:

| Need | State in 5.0.0 | Phase |
|---|---|---|
| A different sequence mixer per layer | `TransformerBlock.attention: MultiHeadAttention` is hard-wired; `gpu_model.rs` `forward_block` / `backward_block` / `decode_block` are fused around attention | 1 |
| Multi-head latent attention (MLA) | Missing | 2 |
| Gated DeltaNet (linear-time recurrent mixer) | Missing | 3 (CPU), 4 (CUDA) |
| Multi-token prediction (MTP) head and self-speculative decode | Missing. `generate_speculative` exists but needs a separate draft model | 5 |
| Muon optimizer | Missing. Roadmap B3 lists it; `Optimizer` is an exhaustive public enum | 6 |
| Progressive residual warmup (ProRes) | Missing | 7 |
| MoE at 16 experts, top-4, `d_model` 1024 | Code is generic, measured only at 8 experts, top-2, 512 wide | 8 |
| Config, checkpoint, parameter counts, docs | Need extension | 9 |

Already present and reused unchanged: GQA attention and the fused flash kernels, RoPE, RMSNorm, SwiGLU, `MoeLayer` with load-balancing and router z-loss, LM-head z-loss, tied embeddings, BF16 mixed precision, the chunked BF16 LM head, activation checkpointing, 8-bit Adam state, `SpikeGuard`, `step_clipped`, `Schedule`, `.rbw` checkpoints, `Decoder` / `BatchDecoder`, speculative-decode verification.

### Non-goals

- Autograd, an N-D tensor type, multi-GPU, or a second backend.
- Loading published Gated DeltaNet or DeepSeek checkpoints. The definitions in this file are normative for RustingBrain; they follow the papers but promise no weight compatibility.
- ONNX export, int8/int4 quantization, LoRA and QAT for the new mixers. Each returns a clear `NetworkError::InvalidConfig` naming the unsupported mixer until someone needs it.
- The image, video and agent model families. They do not use `TransformerBlock` mixers and must stay untouched and green.

## 2. The target shape

Every benchmark and gate in this plan uses this configuration. It is the Kaze-T-v0.2 model card.

| Field | Value |
|---|---|
| `vocab_size` | 49,152 (the RustingLLM BPE retrained for this model: 49,143 pieces plus 9 special tokens), tied embeddings |
| `d_model` | 1024 |
| `n_layers` | 16 |
| Mixers | even layers 0, 2, ..., 14: Gated DeltaNet; odd layers 1, 3, ..., 15: MLA |
| Gated DeltaNet | 8 heads, key 96 per head (768), value 256 per head (2048), short conv 4, output-gate rank 16, chunk 64 |
| MLA | 8 heads, 64 content + 64 RoPE query/key dims per head (128), value 128 per head, KV latent rank 256 |
| Feed-forward, layers 0-2 | dense SwiGLU, `d_ff` 4096 |
| Feed-forward, layers 3-15 | MoE, 16 experts, top-4, `moe_d_ff` 640, no shared expert |
| MTP head | 1 module, applied recurrently to depth 2: projection 2048 to 1024, one block (MLA + dense SwiGLU 4096), shared embedding and LM head |
| Train sequence length | 2048 (`max_seq_len` 8192 for later long-context work) |

Exact parameter counts (computed, `parameter_counts()` must reproduce them):

| Part | Parameters |
|---|---|
| Embedding, tied with the LM head | 50,331,648 |
| Dense SwiGLU, 3 layers at 12,582,912 | 37,748,736 |
| MoE, 13 layers at 31,473,664 (16 experts of 1,966,080 plus a 16,384 router) | 409,157,632 |
| MLA, 8 layers at 2,818,304 | 22,546,432 |
| Gated DeltaNet, 8 layers at 5,847,312 | 46,778,496 |
| RMSNorm gains, 33 of 1024 | 33,792 |
| **Total without MTP** | **566,596,736** |
| MTP module | 17,502,464 |
| **Total in training** | **584,099,200** |
| **Active per token at inference** (4 of 16 experts) | **259,888,256** |
| Active per token in training (with MTP) | 277,390,720 |

Per-layer breakdowns:

- MLA 2,818,304 = `W_Q` 1,048,576 + `W_DKV` 262,144 + `W_KR` 65,536 + `W_UK` 131,072 + `W_UV` 262,144 + `W_O` 1,048,576 + latent norm 256.
- Gated DeltaNet 5,847,312 = `W_q` 786,432 + `W_k` 786,432 + `W_v` 2,097,152 + `W_o` 2,097,152 + `W_a` 8,192 + `W_b` 8,192 + decay bias 8 + decay scale 8 + conv 14,336 + output gate 49,152 + output norm 256.
- MTP 17,502,464 = projection 2,097,152 + MLA 2,818,304 + SwiGLU 12,582,912 + four norms 4,096.

Planning numbers derived from these (estimates until Phase 8 measures them):

- Trunk arithmetic: `6 * 259.9M + 12 * 8 * 2048 * 1024` = 1.76 GFLOP per token (the `docs/baseline.md` MFU formula, attention term for the 8 MLA layers only).
- MTP arithmetic: each depth runs the module and the LM head again, `6 * (17.5M + 50.3M)` plus a small attention term, about 0.43 GFLOP per token on the micro-batches that run it. Depth 2 on every second micro-batch averages 0.43, for 2.19 GFLOP per token in total. By this arithmetic MTP costs 20% of throughput.
- Throughput at 35% / 45% / 55% MFU: 4,970 / 6,390 / 7,810 tokens per second without MTP; 3,990 / 5,130 / 6,270 with it; 3,790 / 4,870 / 5,960 with MTP and a 5% Muon step overhead. The 101.7M dense model measures 66% MFU and MoE measures 0.83 of dense efficiency, so 45% is the planning value and 35% the floor.
- Optimizer memory for 584.1M weights (weights, gradients and state together): FP32 AdamW needs 16 bytes per weight, 8.70 GiB, and does not leave room for activations. 8-bit Adam state needs 10 bytes per weight, 5.44 GiB. Muon needs 12 bytes per weight on the 533.3M hidden-matrix weights with FP32 momentum; with 8-bit Adam state for the rest that is 6.43 GiB, about 1 GiB more than 8-bit AdamW. BF16 momentum brings Muon to 5.44 GiB.

## 3. Design decisions

Locked:

1. **Mixer enum, not a trait object.** `enum Mixer { Attention, Mla, GatedDelta }` in a new `src/mixer.rs`, matched explicitly in CPU and GPU paths. The GPU path needs per-variant fused code anyway, and the repository style is enums (`FeedForward`).
2. **MLA is low-rank algebra around the existing flash kernel.** With 8 heads, 64 + 64 key dims and 128 value dims, the materialized Q, K and V have exactly the layout `cuda_flash` accepts at `head_dim = 128` with `n_kv_heads = n_heads`. No new attention kernel for training. Decode uses the absorbed form on the latent cache.
3. **Gated DeltaNet has two CPU forwards: sequential and chunked.** The sequential recurrence is the definition. The chunked form is what the GPU implements. A test pins them together.
4. **Gated DeltaNet state and chunk algebra stay FP32** under mixed precision. Only the projections around them use BF16 GEMMs.
5. **Backward through Gated DeltaNet stores one state per chunk boundary** and recomputes inside the chunk. No per-token state is ever stored.
6. **The MTP block is an ordinary `TransformerBlock`** (MLA mixer, dense SwiGLU). It reuses every forward, backward and decode path the trunk has.
7. **Muon applies to hidden weight matrices only.** Embedding, router, the 8-row decay/write projections, convolution taps, gains and biases stay on AdamW. `Param` gets an explicit flag; no shape heuristics.
8. **Vocabulary is 49,152** (owner decision, 2026-11-29), as in the source proposal. RustingLLM retrains its BPE and re-tokenizes its corpus (about three CPU hours; its plan, section 3). For RustingBrain this is only a number: 17.6M more embedding weights, and a costlier LM head on every MTP depth.
9. **Muon and ProRes are part of the stack, not options** (owner decision, 2026-11-29). Later, larger models will reuse this framework, so both are built and tested regardless of what the Kaze-T probes say, and both are on by default in the Kaze-T-v0.2 run. Phases 6 and 7 are required.

Decided by a probe, not by this document (the probes are in the RustingLLM plan, section 6):

| Question | Default if the probe is inconclusive |
|---|---|
| Muon or 8-bit AdamW for the long run | Muon. 8-bit AdamW only if Muon is clearly worse, unstable, or over the memory or overhead budget |
| Gated DeltaNet short convolution on or off | On |
| ProRes on or off | On. Off only if it is clearly worse |
| MTP depth 1 or 2, every micro-batch or every second | Depth 2, every second micro-batch |
| Activation checkpoint block size | Smallest that fits 10.5 GiB |

## 4. File map

New files in `src/`:

| File | Responsibility |
|---|---|
| `mixer.rs` | `MixerKind`, `Mixer`, `MixerCache`, `MixerState`; dispatch only |
| `mla.rs` | `MlaConfig`, `Mla`, `MlaCache`, `MlaKvCache`; CPU forward, backward, cached decode |
| `gated_delta.rs` | `GatedDeltaConfig`, `GatedDeltaNet`, `GatedDeltaCache`, `GatedDeltaState`; sequential and chunked CPU forward, backward, step decode |
| `gated_delta_math.rs` | The chunk primitives and their adjoints (triangular solve, decay matrix, masked products), each with its own finite-difference test |
| `mtp.rs` | `MtpConfig`, `MtpHead`, MTP loss assembly, draft step |
| `muon.rs` | `newton_schulz`, the Muon parameter step on the host |
| `gpu_mla.rs` | Device forward, backward, decode for MLA (uses `Gpu`, `Act`, flash kernels) |
| `gpu_gated_delta.rs` | Device forward, backward, decode for Gated DeltaNet |
| `cuda_gated_delta.rs` | CUDA C source for the Gated DeltaNet kernels, compiled like `cuda_flash` |
| `gpu_mtp.rs` | Device MTP forward, loss, backward |

Modified files:

| File | Change |
|---|---|
| `transformer_block.rs` | `attention: MultiHeadAttention` becomes `mixer: Mixer`; `forward_cached` takes `&mut MixerState` |
| `transformer.rs` | Config fields, builder methods, `validate`, `parameter_counts`, `weights_needed`, `Decoder` state, MTP in `train_step` / `accumulate_step` / `evaluate`, residual scales |
| `gpu_model.rs` | `forward_block`, `backward_block`, `decode_block` dispatch on the mixer; `BlockCache` holds a mixer cache enum; `DeviceKv` generalizes to a device mixer state enum |
| `gpu_transformer.rs` | `DeviceParam::step` gains the Muon branch |
| `optimizers.rs` | `Optimizer::Muon`, `#[non_exhaustive]`, schedule unchanged |
| `param.rs` | `Param::hidden_matrix: bool`; Muon dispatch in `Param::step` |
| `cuda_training.rs` | New kernel names in `KERNELS` |
| `checkpoint.rs` | Optimizer state format `RBOPT002` (reads `RBOPT001`) |
| `lib.rs` | Re-exports |
| `examples/bench_kaze.rs`, `examples/vram_probe.rs` | Kaze-shape benchmark and memory probe |
| `roadmap.md`, `CHANGELOG.md`, `docs/baseline.md`, `README.md` | Status, evidence, release notes |

`gpu_model.rs` is already 6,253 lines. New device code goes in the new `gpu_*.rs` files and reaches the shared helpers through `pub(crate)`; do not grow `gpu_model.rs` beyond the dispatch arms.

---

## Phase 0 — Branch, baseline, envelope

**Effort:** 1 to 2 days. **Depends on:** nothing.

**Files:** `Cargo.toml`, `optimizers.rs`, `transformer.rs`, `examples/bench_kaze.rs` (new), `docs/baseline.md`.

- [x] Create the branch `kaze-6.0` from the current `localt` head. Confirm the working tree is clean and `cargo test` and `cargo test --features cuda` are green before any change. Record both test counts.
- [x] Record the 5.0.0 baseline on this machine, idle GPU: `scripts/bench_check.sh`, and `cargo run --release --features cuda --example bench_train_step -- 4 1024 cuda` (expected about 52,890 tokens per second). Append the numbers and the commit hash to `docs/baseline.md` under "Kaze 6.0 baseline".
- [x] (Since 5.1.0 `examples/sweep_arch.rs` already takes the shape, `[checkpointed]` and `[adam8]`, and prints MFU; the dense v0.1 shape is recorded in `docs/baseline.md` under "Kaze-T v0.1 shape". Extend it for the routed shape below instead of adding a second bench, unless the flags no longer fit one line.) Add `examples/bench_kaze.rs`: builds a model from command-line shape flags, runs 5 warm-up and 20 timed `train_step`s on random ids, prints tokens per second, FLOP per token by the `docs/baseline.md` formula, MFU, and peak VRAM from `nvidia-smi`. In this phase it runs the "closest 5.0.0 shape": vocabulary 49,152, `d_model` 1024, 16 layers, GQA 16/4/64 attention everywhere, dense 4096 on layers 0-2, MoE 16 experts top-4 at 640 on layers 3-15, 8-bit Adam state, mixed precision. Usage line: `cargo run --release --features cuda --example bench_kaze -- <batch> <seq_len> [checkpoint_blocks]`.
- [x] Run it at 4 x 1024, 4 x 2048 and 2 x 2048, with checkpoint blocks 0 and 4. Record tokens per second, MFU and VRAM. This is the **attention-everywhere reference**: every later phase compares against it, and it tells us today whether an MoE of this size fits in 12 GB at all.
- [x] Bump the version to `6.0.0-dev`. Add `#[non_exhaustive]` to `Optimizer`, `TransformerConfig`, `RopeScaling`, `MoeConfig` and `FeedForward`. Fix the fallout inside the crate (struct-literal construction in tests moves to builders or `..Default::default()` helpers). Note in `CHANGELOG.md` that the roadmap items marked "blocked until 4.0" (A8, B3, B6) are unblocked by this.

Done 2026-11-29 in the worktree `RustingBrain-kaze6` on branch `kaze-6.0`, created from 5.1.0 (e5c5a25), not from `localt`. The 5.1.0 numbers in `docs/baseline.md` serve as the starting baseline. Host suite 591 pass; CUDA suite 713 pass, plus the 2 `gpu_shape` failures already present at 5.1.0. `bench_kaze` is a separate example: `sweep_arch` has no expert-layer range flag. The `#[non_exhaustive]` change caused no fallout in the crate, the examples or RustingLLM. The roadmap items A8, B3 and B6 have no `roadmap.md` in this repository, so that note was dropped; A8 is in Phase 8.4. Phase 1's pin test `a_config_without_mixers_builds_the_5_0_model` and its fixture `tests/fixtures/tiny_5_1.rbw` were written here, before any refactor. Results and the G0 verdict are in `docs/baseline.md`, "Kaze 6.0 baseline".

**Gate G0:** all tests green; the reference shape trains at 4 x 2048 with peak VRAM at or under 10.5 GiB in at least one checkpoint setting. If it does not fit, stop and resolve memory first (Phase 8 memory ladder), because nothing later makes the model smaller. **Passed 2026-11-29 with all 16 blocks checkpointed:** 6,915 tokens per second, 54.0% MFU, about 9.7 GiB for the process. With 0, 4 or 8 checkpointed blocks it runs out of memory. About 3.5 GiB of fixed cost is still unaccounted for; Phase 8.2 finds it.

## Phase 1 — Per-layer mixer dispatch

**Effort:** 2 to 3 days. **Depends on:** Phase 0. Pure refactor, no behavior change.

**Files:** create `src/mixer.rs`; modify `transformer_block.rs`, `transformer.rs`, `gpu_model.rs`, `lib.rs`.

**Interfaces produced:**

```rust
// src/mixer.rs
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum MixerKind { Attention, Mla, GatedDelta }

pub enum Mixer {
    Attention(MultiHeadAttention),
    // Mla and GatedDelta arrive in phases 2 and 3.
}

pub enum MixerCache { Attention(/* the existing attention training cache type */) }

/// What a decode session keeps per layer.
pub enum MixerState { Attention(KvCache) }

impl Mixer {
    pub fn kind(&self) -> MixerKind;
    pub fn forward_train(&self, input: &Matrix, layout: Layout<'_>)
        -> Result<(Matrix, MixerCache), NetworkError>;
    pub fn backward(&mut self, cache: &MixerCache, grad_output: &Matrix)
        -> Result<Matrix, NetworkError>;
    pub fn forward_cached(&self, input: &Matrix, state: &mut MixerState)
        -> Result<Matrix, NetworkError>;
    pub fn new_state(&self) -> MixerState;
    pub fn params_mut(&mut self) -> Vec<&mut Param>;
}
```

```rust
// TransformerConfig, new field
/// One entry per layer. Empty means attention in every layer.
#[serde(default)]
pub mixers: Vec<MixerKind>,
```

Builder: `TransformerBuilder::mixers(self, kinds: impl IntoIterator<Item = MixerKind>) -> Self`. `validate()` rejects a non-empty list whose length is not `n_layers`, and rejects `Mla` / `GatedDelta` until their configs exist.

Steps:

- [ ] Write the test first: `transformer::tests::a_config_without_mixers_builds_the_5_0_model` builds the default model at seed 7, runs one `train_step` on fixed ids, and compares loss and the first 16 logits against constants captured on the 5.0.0 baseline commit before the refactor. It must pass before and after.
- [ ] Introduce `Mixer` with the single `Attention` variant; rename the `TransformerBlock` field to `mixer`; route `forward_train`, `forward_cached` and `backward` through it.
- [ ] `Decoder` and `BatchDecoder` hold `Vec<MixerState>` instead of `Vec<KvCache>`.
- [ ] In `gpu_model.rs`, split the attention half of `forward_block`, `backward_block` and `decode_block` into `forward_mixer`, `backward_mixer`, `decode_mixer`, each a `match block.mixer` with one arm. `BlockCache` holds a `GpuMixerCache` enum; `DeviceKv` becomes one variant of a `DeviceMixerState` enum. The fused GEMM-with-`beta = 1` residual add stays inside the attention arm.
- [ ] Parameter order returned by `params_mut` must not change, or 5.0.0 checkpoints and optimizer state files stop loading. Add `transformer::tests::a_5_0_checkpoint_still_loads` with a tiny committed `.rbw` fixture written by 5.0.0.

**Gate G1:** every existing test passes unchanged; `bench_train_step 4 1024 cuda` within 1% of the Phase 0 number; the fixture checkpoint loads and produces identical logits.

## Phase 2 — Multi-head latent attention

**Effort:** 4 to 6 days. **Depends on:** Phase 1.

**Files:** create `src/mla.rs`, `src/gpu_mla.rs`; modify `mixer.rs`, `transformer.rs`, `gpu_model.rs` (dispatch arms), `cuda_training.rs` (kernel names).

### Definition

Input `X` is the pre-normed block input, `T` rows of width `d`. `H` heads, content dim `d_n`, RoPE dim `d_r`, value dim `d_v`, latent rank `r`. Kaze values: 8, 64, 64, 128, 256.

```
Q   = X W_Q^T                     T x H(d_n + d_r)   per head: [q_n ; q_r]
C   = RMSNorm_r(X W_DKV^T)        T x r              the KV latent
K_n = C W_UK^T                    T x H d_n
V   = C W_UV^T                    T x H d_v
k_r = X W_KR^T                    T x d_r            one RoPE key shared by all heads
q_r, k_r <- RoPE(position)        rotate only these d_r dims
key of head h at row j:   [K_n[j, h] ; k_r[j]]
score(i, j, h) = (q_n[i,h] . K_n[j,h] + q_r[i,h] . k_r[j]) / sqrt(d_n + d_r),  causal softmax over j <= i
o[i, h] = sum_j a(i, j, h) V[j, h]
Y = concat_h(o) W_O^T
```

Backward, given `dY`: `dO = dY W_O`; attention backward gives `dQ`, `dK`, `dV` in the materialized layout; then `dK_n` is the content slice, `dk_r` is the sum over heads of the RoPE slice (un-rotated with the transpose rotation), `dC = dK_n W_UK + dV W_UV` through the latent RMSNorm, and `dX` is the sum of the four projection paths (`W_Q`, `W_DKV`, `W_KR`).

Decode keeps, per token, the latent `C` row (256) and the rotated `k_r` row (64): 320 values instead of the 2 x 4 x 64 = 512 of the current GQA cache. A new token's scores use the absorbed form, which never expands old keys:

```
q~[h]  = W_UK[h]^T q_n[h]                    r-wide, once per new token
score(j, h) = (q~[h] . C[j] + q_r[h] . k_r[j]) / sqrt(d_n + d_r)
o[h]   = W_UV[h] (sum_j a(j, h) C[j])
```

### Interfaces produced

```rust
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MlaConfig {
    pub n_heads: usize,      // 8
    pub content_dim: usize,  // 64, d_n
    pub rope_dim: usize,     // 64, d_r, must be even
    pub value_dim: usize,    // 128, d_v
    pub kv_rank: usize,      // 256, r
}

pub struct Mla { /* seven Params, RoPE table */ }
pub struct MlaCache { /* what backward needs */ }
pub struct MlaKvCache { /* latent rows, rotated k_r rows, length */ }

impl Mla {
    pub fn new(config: &MlaConfig, d_model: usize, max_seq_len: usize, rope_base: f32, rng: &mut impl Rng) -> Self;
    pub fn forward_train(&self, input: &Matrix, layout: Layout<'_>) -> Result<(Matrix, MlaCache), NetworkError>;
    pub fn backward(&mut self, cache: &MlaCache, grad_output: &Matrix) -> Result<Matrix, NetworkError>;
    pub fn forward_cached(&self, input: &Matrix, cache: &mut MlaKvCache) -> Result<Matrix, NetworkError>;
}
```

`TransformerConfig` gains `#[serde(default)] pub mla: Option<MlaConfig>`; the builder gains `.mla(config)`. `validate()` requires `mla` to be set when any layer is `MixerKind::Mla`, and requires `content_dim + rope_dim == value_dim` and that sum to be 64 or 128 when mixed precision is on (the flash kernel's `eligible` rule). Other shapes run on the three-kernel fallback.

### Tasks

- [ ] **2.1 CPU forward and cached decode.** Tests in `mla::tests`: `an_mla_layer_with_full_rank_latent_matches_plain_attention` (set `r = d`, `W_DKV = I`, latent norm off for the test via a private constructor, copy weights into a `MultiHeadAttention` of head dim `d_n + d_r` whose RoPE covers only the last `d_r` dims by hand-built reference math, compare outputs to `1e-5`); `cached_decode_matches_the_training_forward` (feed 12 tokens one at a time through `forward_cached`, compare each row with `forward_train` to `1e-4`); `the_future_does_not_leak` (changing row 7 leaves rows 0-6 unchanged).
- [ ] **2.2 CPU backward.** Tests: `backward_matches_finite_differences` (input), plus one weight test per parameter: `query_weight_`, `down_projection_`, `rope_key_`, `key_up_`, `value_up_`, `output_weight_`, `latent_norm_gain_gradient_matches_finite_differences`. Shapes: `d = 16`, 2 heads, `d_n = d_r = 4`, `d_v = 8`, `r = 6`, 5 rows.
- [ ] **2.3 Wire into `Mixer`, config, builder, `parameter_counts`, save/load.** Tests: `transformer::tests::an_mla_model_trains_on_the_host` (loss falls over 30 steps on a repeating sequence), `an_mla_model_round_trips_through_save_bin`, `parameter_counts_include_mla` (2,818,304 for the Kaze layer).
- [ ] **2.4 Device forward.** In `gpu_mla.rs`: one packed BF16 GEMM for `[W_Q ; W_DKV ; W_KR]` (as the QKV pack does today), latent RMSNorm, one packed GEMM for `[W_UK ; W_UV]`, a small `mla_assemble` kernel that writes the flash-layout Q, K, V buffers (copies the shared `k_r` into each head's key and applies RoPE to the `d_r` slices), the existing `flash_attention`, and the output GEMM with `beta = 1` as the residual add. Test: `gpu_mla::tests::mla_forward_matches_cpu_or_skips_without_device` (FP32 path `1e-4`, mixed precision `3e-2` relative, the tolerances the attention tests use).
- [ ] **2.5 Device backward.** Existing `flash_attention_backward`, then an `mla_disassemble_grad` kernel (splits `dK`, sums the RoPE slice over heads, un-rotates), then GEMMs accumulating the seven weight gradients and `dX`. Tests: `mla_backward_matches_cpu_or_skips_without_device` (input gradient and every weight gradient), `an_mla_train_step_on_the_device_matches_the_host_or_skips_without_device`.
- [ ] **2.6 Device decode.** `DeviceMixerState::Mla` holds paged BF16 latent and `k_r` buffers like `DeviceKv`. One `mla_decode` kernel does absorbed scores, softmax and the latent mix per head. Prompt ingestion of many tokens at once runs the training forward and stores `C` and `k_r`. Tests: `mla_decode_matches_the_host_decoder_or_skips_without_device`, `a_forked_mla_decoder_continues_identically_or_skips_without_device`.
- [ ] **2.7 Measure.** `bench_kaze` with MLA in every layer against the Phase 0 reference. Record in `docs/baseline.md`.

**Gate G2:** all tests green; an all-MLA model at the Kaze shape trains within 10% of the tokens per second of the GQA reference (the extra GEMMs are small; a larger gap means the assemble kernels or packs are wrong); activation checkpointing works with MLA layers (`checkpoint(4)` gives the same loss as `checkpoint(0)` to `1e-5` on the host).

## Phase 3 — Gated DeltaNet, CPU reference

**Effort:** 5 to 7 days. **Depends on:** Phase 1. Can run in parallel with Phase 2.

**Files:** create `src/gated_delta.rs`, `src/gated_delta_math.rs`; modify `mixer.rs`, `transformer.rs`.

### Definition (normative)

Input `x_t` is the pre-normed block input. `H` heads; per head key width `d_k`, value width `d_v`. Kaze values: 8, 96, 256. All of this is per head except the projections.

```
1. q' = SiLU(conv(W_q x)),  k' = SiLU(conv(W_k x)),  v = SiLU(conv(W_v x))
   conv(z)_t[c] = sum_{j=0..3} w_c[j] * z_{t-j}[c],  z before the sequence start is 0   (depthwise, causal)
2. q = q' / max(|q'|, 1e-6),  k = k' / max(|k'|, 1e-6)        L2 norm per head
3. beta_t      = sigmoid(W_b x_t)                               write strength, one scalar per head
   log alpha_t = -exp(lambda) * softplus(W_a x_t + b_a)         decay, one scalar per head, alpha in (0, 1)
4. S_0 = 0  (d_v x d_k)
   S_t = alpha_t * S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
   o_t = S_t q_t
5. y_t = RMSNorm(o_t; g_o) * sigmoid(W_g2 W_g1 x_t)            output gate, low rank 16; g_o shared by heads
   out_t = W_o concat_h(y_t)
```

Initialization: `W_*` as `Linear` does today; `w_c = [1, 0, 0, 0]` plus N(0, 0.02) so the convolution starts near identity; `lambda = 0`; `b_a` per head is the inverse softplus of a decay time spaced log-uniformly from 0.001 to 0.1 across heads (alpha from about 0.999 down to 0.905); `W_a`, `W_b` N(0, 0.02).

`conv_size = 0` disables step 1's convolution and SiLU (`q' = W_q x`, and so on).

### Chunked form (what the GPU runs)

Derivation: with `gamma_t = prod_{i<=t} alpha_i` inside a chunk and `S~_t = S_t / gamma_t`, the gated recurrence is the plain delta rule on values `v_t / gamma_t`, so the DeltaNet WY representation applies. Rewriting it so that only ratios `gamma_t / gamma_i <= 1` appear gives a form that cannot overflow.

For one chunk of `C` rows with incoming state `S_0`, rows stacked as `Q`, `K` (`C x d_k`), `V` (`C x d_v`); `c_t = sum_{i<=t} log alpha_i`, `gamma_t = exp(c_t)`, `Gamma[t, i] = exp(c_t - c_i)` for `t >= i`:

```
G  = K K^T                                  C x C
A  = Q K^T                                  C x C
N  = strict_lower(G * Gamma)                elementwise product, zero on and above the diagonal
L  = I + diag(beta) N                       unit lower triangular
U  = L^-1 diag(beta) V                      forward substitution, C x d_v
W^ = L^-1 diag(beta) diag(gamma) K          forward substitution, C x d_k
D  = U - W^ S_0^T                           C x d_v
M  = lower(A * Gamma)                       diagonal included
O  = diag(gamma) Q S_0^T + M D              C x d_v, row t is o_t
S_C = gamma_C S_0 + D^T diag(gamma_C / gamma) K
```

Check for `C = 1`: `O = alpha S_0 q + beta v (k.q) - alpha beta S_0 k (k.q)`, which is `S_1 q` from the recurrence.

### Backward of one chunk

Given `dO` and `dS_C` (the gradient arriving from the next chunk), with `E = diag(gamma_C / gamma)`:

```
dD   = M^T dO + E K dS_C^T
dS_0 = gamma_C dS_C + dO^T diag(gamma) Q - dD^T W^
dM   = lower(dO D^T);  dA = dM * Gamma;  dQ = diag(gamma) dO S_0 + dA K;  dK = dA^T Q + E D dS_C
R_U  = L^-T dD;        dV = diag(beta) R_U
R_W  = L^-T (-dD S_0); dK += diag(beta * gamma) R_W
dbeta  = rowsum(R_U * (V - N U)) + rowsum(R_W * (diag(gamma) K - N W^))
dN   = -strict_lower(diag(beta) (R_U U^T + R_W W^^T))
dG   = dN * Gamma;     dK += (dG + dG^T) K
dGamma = dM * A + dN * G            (on their respective triangles)
dgamma_t  += rowsum_t(dO * (Q S_0^T)) + beta_t rowsum_t(R_W * K)        direct gamma terms
dgamma, dGamma, and the E term  ->  dc  ->  dlog alpha by a reverse cumulative sum
```

Chunks are processed last to first, carrying `dS_0` into the previous chunk as its `dS_C`. These formulas are a derivation aid. The finite-difference tests are the authority: where a test and a formula disagree, the test wins and this section gets corrected.

### Interfaces produced

```rust
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GatedDeltaConfig {
    pub n_heads: usize,    // 8
    pub key_dim: usize,    // 96 per head
    pub value_dim: usize,  // 256 per head
    pub conv_size: usize,  // 4, or 0 for none
    pub gate_rank: usize,  // 16
    pub chunk: usize,      // 64
}

pub struct GatedDeltaNet { /* Params as listed in section 2 */ }
pub struct GatedDeltaCache { /* projections, gates, one state per chunk boundary */ }
/// Decode state: S per head, plus the last conv_size - 1 pre-convolution rows.
pub struct GatedDeltaState { /* ... */ }

impl GatedDeltaNet {
    pub fn new(config: &GatedDeltaConfig, d_model: usize, rng: &mut impl Rng) -> Self;
    /// Token-by-token recurrence. The definition; used by tests and by decode.
    pub fn forward_sequential(&self, input: &Matrix, layout: Layout<'_>) -> Result<Matrix, NetworkError>;
    /// Chunked form. Training path.
    pub fn forward_train(&self, input: &Matrix, layout: Layout<'_>) -> Result<(Matrix, GatedDeltaCache), NetworkError>;
    pub fn backward(&mut self, cache: &GatedDeltaCache, grad_output: &Matrix) -> Result<Matrix, NetworkError>;
    pub fn forward_cached(&self, input: &Matrix, state: &mut GatedDeltaState) -> Result<Matrix, NetworkError>;
}
```

```rust
// src/gated_delta_math.rs — each function has a matching `*_backward` and a finite-difference test
pub fn unit_lower_solve(n: &Matrix, beta: &[f32], rhs: &Matrix) -> Matrix;          // (I + diag(beta) N)^-1 rhs
pub fn unit_lower_solve_transpose(n: &Matrix, beta: &[f32], rhs: &Matrix) -> Matrix;
pub fn decay_matrix(log_alpha: &[f32]) -> (Vec<f32>, Matrix);                        // gamma, Gamma
pub fn depthwise_causal_conv(input: &Matrix, taps: &Matrix, seq_len: usize) -> Matrix;
pub fn l2_normalize_heads(input: &Matrix, head_dim: usize) -> (Matrix, Vec<f32>);
```

`TransformerConfig` gains `#[serde(default)] pub gated_delta: Option<GatedDeltaConfig>`; the builder gains `.gated_delta(config)`.

### Tasks

- [ ] **3.1 Math primitives.** One finite-difference test per primitive and per argument (`unit_lower_solve_backward_matches_finite_differences_in_rhs`, `..._in_n`, `..._in_beta`, `decay_matrix_backward_...`, `depthwise_causal_conv_backward_...` for input and taps, `l2_normalize_backward_...`). Padding rule for batches: sequences are independent; a padded row is skipped (state passes through unchanged, output zero).
- [ ] **3.2 Sequential forward and step decode.** Tests: `a_layer_with_no_decay_and_full_write_stores_and_recalls` (alpha forced to 1, beta to 1, orthonormal keys: querying with key `i` returns value `i` exactly — the delta rule's defining property); `with_beta_zero_the_state_only_decays`; `step_decode_matches_the_sequential_forward` (`1e-5`); `the_future_does_not_leak`; `batched_sequences_do_not_mix`.
- [ ] **3.3 Chunked forward.** Tests: `chunked_forward_matches_sequential` for chunk sizes 1, 4, 16 and a sequence length that is not a multiple of the chunk (37 rows), tolerance `1e-4`; `chunked_forward_is_stable_under_strong_decay` (alpha near 0.05 for 64 rows: outputs finite and equal to sequential to `1e-3`).
- [ ] **3.4 Backward.** Tests: `backward_matches_finite_differences` (input, across a chunk boundary: 10 rows, chunk 4), and one weight test per parameter group: `W_q`, `W_k`, `W_v`, `W_o`, `W_a`, `W_b`, `b_a`, `lambda`, conv taps, `W_g1`, `W_g2`, `g_o`. Shapes: `d = 12`, 2 heads, `d_k = 3`, `d_v = 4`. Use `epsilon = 1e-3` and tolerance `2e-2`; if FP32 noise through the solve breaks a test, lower `epsilon` sensitivity by reducing depth of the test shape, not by loosening the tolerance.
- [ ] **3.5 Wire into `Mixer`, config, builder, `parameter_counts`, save/load, `Decoder`.** Tests: `a_gated_delta_model_trains_on_the_host`, `a_hybrid_model_round_trips_through_save_bin`, `parameter_counts_include_gated_delta` (5,847,312 for the Kaze layer), `a_hybrid_decoder_matches_the_training_forward` (alternating mixers, 4 layers, 20 tokens), `a_forked_hybrid_decoder_continues_identically`.
- [ ] **3.6 Host learning check.** A 4-layer hybrid (Gated DeltaNet, MLA, Gated DeltaNet, MLA) and a 4-layer attention model of equal parameter count each train 300 steps on the repository's markdown corpus (the corpus the MoE loss checks use). Record both curves in `docs/baseline.md`. The hybrid must reach a held-out loss no worse than 1.05 times the attention model's. This is the first evidence that the layer learns, not only that its gradients are right.

**Gate G3:** all tests green; the learning check passes.

## Phase 4 — Gated DeltaNet on CUDA

**Effort:** 7 to 12 days. The largest and riskiest phase. **Depends on:** Phases 1 and 3.

**Files:** create `src/cuda_gated_delta.rs`, `src/gpu_gated_delta.rs`; modify `gpu_model.rs` (dispatch arms), `cuda_training.rs`.

### Kernel plan

The work per layer splits into three parts with different shapes:

| Part | Shape | Implementation |
|---|---|---|
| Projections `W_q`, `W_k`, `W_v` (one packed GEMM), gate projections, `W_o` (GEMM with `beta = 1` residual add) | Dense GEMM, BF16 operands | Existing `linear_packed_act` and `pack` |
| Convolution, SiLU, L2 norm, gates, output RMSNorm and gate | Elementwise or 4-tap, per row | Small new kernels: `gdn_conv_silu`, `gdn_l2norm`, `gdn_gates`, `gdn_out_norm_gate`, and their backward twins |
| Intra-chunk algebra: `G`, `A`, `Gamma`, `N`, the two triangular solves | `batch * heads * chunks` independent `C x C` problems (4 x 8 x 32 = 1,024 at 4 x 2048) | `gdn_chunk_prepare`: one thread block per (sequence, head, chunk); `G`, `A` in shared memory (2 x 16 KB at `C = 64`); forward substitution row by row, parallel over columns; writes `U`, `W^`, `M` to global FP32 buffers |
| Inter-chunk scan: `D`, `O`, `S_C` | Sequential over chunks, parallel over `batch * heads` (32); each step is three small GEMMs of 64 x 96 x 256 | `gdn_chunk_scan`: launched once per chunk index (32 launches per layer at `T = 2048`), state in an FP32 buffer `batch * heads * d_v * d_k`; saves `S_0` of each chunk for backward |

Backward mirrors this in reverse: `gdn_chunk_scan_backward` once per chunk from last to first (carries `dS`, emits `dD`, `dQ`, partial `dK`, `dgamma`), then `gdn_chunk_prepare_backward` over all chunks in parallel (transpose solves, `dV`, `dK`, `dbeta`, `dc`), then the elementwise backward kernels and the gradient GEMMs.

Arithmetic per token per layer, forward: about 0.9M multiply-adds for the chunk algebra against 5.85M for the projections, so the new kernels are roughly 15% of the layer and need not reach GEMM efficiency. Memory for backward: one FP32 state per chunk boundary is 32 x 8 x 24,576 x 4 bytes = 25 MB per sequence per layer, 100 MB per layer at batch 4.

First landing uses plain FP32 CUDA C loops in the chunk kernels. Tensor-core `mma.sync` for the scan GEMMs is a later optimization, taken only if the profile shows the scan above 15% of a step.

### Tasks

- [ ] **4.1 Elementwise kernels, forward and backward**, each tested against the Phase 3 primitive: `gdn_conv_silu_matches_cpu_or_skips_without_device`, and likewise for `l2norm`, `gates`, `out_norm_gate`, and each backward.
- [ ] **4.2 `gdn_chunk_prepare`** against `gated_delta_math`: `U`, `W^`, `M` equal to `1e-4` on random chunks, including a short final chunk and padded rows.
- [ ] **4.3 `gdn_chunk_scan`** and the full device forward: `gated_delta_forward_matches_cpu_or_skips_without_device` (FP32 `1e-4`; mixed precision `3e-2` relative), at 2 sequences x 150 rows, chunk 64.
- [ ] **4.4 Device backward:** `gated_delta_backward_matches_cpu_or_skips_without_device` checks the input gradient and every weight gradient; `a_gated_delta_train_step_on_the_device_matches_the_host_or_skips_without_device`.
- [ ] **4.5 Device decode.** `DeviceMixerState::GatedDelta` holds the FP32 state and the convolution tail. A `gdn_step` kernel applies one token per sequence; prompt ingestion runs the chunked forward and keeps the final state. Tests: `gated_delta_decode_matches_the_host_decoder_or_skips_without_device`, `a_forked_hybrid_decoder_on_the_device_continues_identically_or_skips_without_device` (fork must copy the state, not alias it).
- [ ] **4.6 Checkpointing.** `backward_block` under activation checkpointing recomputes the block forward; verify with `a_checkpointed_hybrid_step_matches_an_unchecked_one_or_skips_without_device`.
- [ ] **4.7 Mixed-precision loss check.** Extend `examples/bf16_loss_check.rs` (or add a hybrid mode) to train a small hybrid 500 steps in FP32 and in mixed precision on the markdown corpus; the two final losses must agree within 1%, as the existing MoE checks require. Record in `docs/baseline.md`.
- [ ] **4.8 Profile and tune.** `bench_kaze` with the 1:1 hybrid, dense FFN everywhere first, then the full Kaze shape. `examples/profile_step.rs` kernel split. Optimize only kernels above 5% of the step. Record tokens per second, MFU, kernel split, VRAM.

**Gate G4 (the architecture kill-switch feeds from here):** all tests green; a Gated DeltaNet layer costs no more wall-clock than a GQA attention layer at 4 x 2048 (forward plus backward, from the kernel trace); the hybrid at the full Kaze shape reaches at least 4,970 tokens per second (35% MFU) before MTP is added. After this gate the RustingLLM plan runs its mini-scale architecture probe (hybrid against attention at equal active parameters). If the hybrid loses that probe by more than 2% validation loss, stop here and decide with the user before building Phases 5 to 7.

## Phase 5 — MTP head and self-speculative decode

**Effort:** 3 to 5 days. **Depends on:** Phase 2 (the MTP block uses MLA). Device work depends on Phase 4 only through the shared dispatch.

**Files:** create `src/mtp.rs`, `src/gpu_mtp.rs`; modify `transformer.rs`, `gpu_model.rs`.

### Definition

`h_i` is the trunk's last block output at position `i`, before the final norm. `E` is the embedding, tied with the LM head. One module, reused at every depth `k = 1..D`:

```
z_i^k   = W_p [ RMSNorm_a(h_i^{k-1}) ; RMSNorm_b(E[t_{i+k}]) ]      2d -> d,   h^0 = h
h^k     = Block_mtp(z^k)                                           causal over i, position i for RoPE
logits  = LMHead(RMSNorm_final(h_i^k))    ->   target t_{i+k+1}
L       = L_main + (lambda / D) * sum_k L_k
```

Positions without a target (`i + k + 1` past the sequence end or unsupervised) are masked. Gradients flow into the trunk through `h` and into the embedding through both `E[t_{i+k}]` and the head. The final norm and head are shared with the main path.

At inference the head drafts: after the trunk emits `t_{i+1}`, depth 1 predicts `t_{i+2}` and depth 2 predicts `t_{i+3}`, each feeding its own greedy choice forward. The trunk then verifies all drafts in one multi-token step; the longest prefix matching the trunk's own greedy choice is kept. Output is identical to plain greedy decoding by construction.

### Interfaces produced

```rust
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MtpConfig {
    pub depth: usize,        // 2
    pub mixer: MixerKind,    // Mla
    pub loss_weight: f32,    // lambda, 0.3; changeable at run time
}

// TransformerConfig
#[serde(default)] pub mtp: Option<MtpConfig>,

// TransformerBuilder
pub fn mtp(self, config: MtpConfig) -> Self;

// TransformerLm
pub fn set_mtp_loss_weight(&mut self, weight: f32);
/// Skip the MTP path for the next training steps (0 = every step, n = every n-th call).
pub fn set_mtp_every(&mut self, every: usize);
pub fn generate_self_speculative(&self, prompt: &[u32], max_new: usize, stop: Option<u32>)
    -> Result<SpeculativeOutput, NetworkError>;   // reuses the existing speculative output/stats type

// TotalLoss gains
pub mtp_loss: f32,   // mean over depths, 0 when the head is absent or skipped
```

Checkpoints written with an MTP head load into a model built without one (the head's weights are skipped) so that serving can drop the 17.5M parameters, and `save_bin` gains nothing new: the config decides.

### Tasks

- [ ] **5.1 Host forward, loss, backward.** Tests: `mtp_loss_gradient_matches_finite_differences` (through the projection, the block, and into `h`); `mtp_targets_are_shifted_by_depth` (a sequence `0, 1, 2, ...` and a head forced to copy: the depth-`k` target at `i` is `i + k + 1`); `a_zero_mtp_weight_leaves_the_trunk_gradient_unchanged`; `mtp_respects_the_supervised_mask`.
- [ ] **5.2 Device path.** MTP forward and backward reuse `forward_block` / `backward_block`; the LM head and cross-entropy reuse the chunked BF16 head kernels, called once per depth. Test: `an_mtp_train_step_on_the_device_matches_the_host_or_skips_without_device`.
- [ ] **5.3 Self-speculative decode**, host and device. Rollback after a rejected draft: KV caches truncate as `generate_speculative_with` already does; a Gated DeltaNet state cannot truncate, so the decoder snapshots the states before the verification step and, on a partial reject, restores and replays the accepted tokens. Tests: `self_speculative_output_equals_greedy_output` (20 prompts, hybrid model), `..._on_the_device_or_skips_without_device`, `a_rejected_draft_restores_the_recurrent_state`.
- [ ] **5.4 Measure.** Training cost of MTP at depth 1 and 2 (`bench_kaze --mtp-depth`), and acceptance rate plus tokens per second of self-speculative decode on a small trained model. Record in `docs/baseline.md`.

**Gate G5:** all tests green; MTP at depth 2 on every second micro-batch costs at most 25% of training throughput (the arithmetic in section 2 predicts 20%); self-speculative output equals greedy output exactly.

## Phase 6 — Muon

**Effort:** 4 to 5 days. **Depends on:** Phase 0 only. Can run in parallel with Phases 2 to 5. Required: Muon is the default optimizer of the Kaze-T-v0.2 run and of the larger models planned after it.

**Files:** create `src/muon.rs`; modify `optimizers.rs`, `param.rs`, `gpu_transformer.rs`, `checkpoint.rs`, `transformer.rs`.

### Definition

For a hidden matrix `W` (`rows x cols`) with gradient `G`:

```
B  <- mu * B + G                          momentum buffer, mu = 0.95
G' =  G + mu * B                          Nesterov
X  =  G' / (|G'|_F + 1e-7);  if rows > cols work on X^T
repeat 5 times:  A = X X^T;  X = a X + (b A + c A A) X       a, b, c = 3.4445, -4.7750, 2.0315
W  <- W - lr * (0.2 * sqrt(max(rows, cols)) * X + weight_decay * W)
```

The `0.2 * sqrt(max(rows, cols))` factor matches the update size to AdamW's, so both parameter groups share one learning rate, one schedule and one weight decay (the scaling from "Muon is Scalable for LLM Training"; confirm the constant against the paper when the phase starts). Every parameter with `hidden_matrix == false` takes the AdamW step with the same `lr`.

`hidden_matrix` is true for: SwiGLU `gate` / `up` / `down` (dense and every expert); MLA `W_Q`, `W_DKV`, `W_KR`, `W_UK`, `W_UV`, `W_O`; Gated DeltaNet `W_q`, `W_k`, `W_v`, `W_o`, `W_g1`, `W_g2`; attention projections; the MTP projection. False for: the embedding, MoE routers, `W_a`, `W_b`, convolution taps, gains, biases.

### Interfaces produced

```rust
// optimizers.rs
Optimizer::Muon {
    learning_rate: f32, momentum: f32, nesterov: bool, ns_steps: usize, weight_decay: f32,
    beta1: f32, beta2: f32, epsilon: f32,   // the AdamW half
}
pub fn muon(learning_rate: f32, weight_decay: f32) -> Optimizer;   // 0.95, true, 5, AdamW 0.9 / 0.95 / 1e-8

// muon.rs
pub fn newton_schulz(gradient: &Matrix, steps: usize) -> Matrix;

// param.rs
pub hidden_matrix: bool,   // on Param; set by the model builder
```

### Tasks

- [ ] **6.1 `newton_schulz` on the host.** Tests: `newton_schulz_output_has_singular_values_near_one` (random 12 x 20 and 20 x 12: all singular values of the result within [0.6, 1.2], computed from the eigenvalues of `X X^T` by power iteration on the extremes); `newton_schulz_keeps_the_singular_vectors` (`X^T G` is symmetric positive to tolerance); `an_orthogonal_input_is_a_fixed_point_up_to_scale`.
- [ ] **6.2 Host step and dispatch.** Tests: `muon_moves_matrices_and_adam_moves_the_rest`; `a_muon_step_has_the_expected_update_norm` (Frobenius norm of the matrix update is about `lr * 0.2 * sqrt(max) * sqrt(min)`); `muon_trains_the_small_model` (loss falls over 50 steps).
- [ ] **6.3 Device step.** Newton-Schulz as cuBLAS GEMMs on device buffers; FP32 first. `DeviceParam::step` Muon branch uses `moment1` as the momentum buffer and allocates no `moment2`. Tests: `a_muon_step_on_the_device_matches_the_host_or_skips_without_device`. With 8-bit state enabled, Adam-group parameters keep 8-bit moments and Muon parameters keep FP32 momentum; the combination is tested (`muon_with_8bit_adam_state_steps_or_skips_without_device`).
- [ ] **6.4 Optimizer state on disk.** `RBOPT002`: per parameter, a tag (Adam two moments, Muon one moment, none) then the data. `RBOPT001` files still load. Tests: `muon_state_round_trips`, `an_rbopt001_file_still_loads`.
- [ ] **6.5 Measure.** Step overhead at the Kaze shape (estimate: 9.4 TFLOP of Newton-Schulz per optimizer step; about 5% of a 65,536-token step if run as BF16 GEMMs, about 18% as FP32). If FP32 overhead is above 8% at `accumulate = 8`, move the iteration to BF16 operands with FP32 accumulation and re-verify 6.1's bounds on the device. Then the roadmap B3 comparison: Muon against AdamW on the 101.7M benchmark model for 30M tokens, loss per token and per second. Record in `docs/baseline.md`.

- [ ] **6.6 BF16 momentum on the device.** Muon is the default optimizer of the run and FP32 momentum costs about 1 GiB more than 8-bit AdamW (section 2), so this is planned work, not a fallback. `TransformerLm::set_bf16_muon_momentum(true)` after `to_cuda`: the momentum buffer of every `hidden_matrix` parameter is stored as BF16 (2 bytes per weight), widened to FP32 for `B <- mu * B + G` and for Newton-Schulz, and narrowed on store. Each step adds about 5% of the buffer's steady-state size, well above BF16 resolution (0.4%), and the orthogonalization discards scale, so the rounding should not matter; the test checks that instead of assuming it. Save and load convert to and from FP32, so `RBOPT002` files do not depend on the setting. Tests: `bf16_momentum_tracks_fp32_momentum` (200 steps on a small model, final loss within 1%), `bf16_momentum_round_trips_through_a_checkpoint_or_skips_without_device`. Not planned: 8-bit Muon momentum (9 bytes per weight, 4.94 GiB at the Kaze shape). It is the next rung for larger models if BF16 is not enough.

**Gate G6:** all tests green; Muon overhead at the Kaze shape at or under 8% of a training step; optimizer memory with Muon and BF16 momentum at or under that of 8-bit AdamW (5.44 GiB for weights, gradients and state at the Kaze shape).

## Phase 7 — Progressive residual warmup

**Effort:** 1 day. **Depends on:** nothing. Built first, against the 5.0 `TransformerBlock`, and released as 5.1.0 for Kaze-T-v0.1. Phase 1 must carry the scale through the new mixer dispatch; the tests below stay green across it. Required: the owner wants ProRes in v0.1 and in later models.

"ProRes" in the source proposal is Progressive Residual Warmup (arXiv 2603.05369): each layer's residual branch is multiplied by a factor that ramps from 0 to 1, with deeper layers ramping later. RustingBrain only needs the mechanism; the schedule belongs to the trainer.

**Interface produced:**

```rust
// TransformerLm
/// One factor per layer, applied to both residual branches of that layer. Empty = all ones.
pub fn set_residual_scales(&mut self, scales: &[f32]) -> Result<(), NetworkError>;
```

- [x] Host: branch output times the factor in the forward, branch gradient times the factor in the backward. Tests: `a_zero_residual_scale_makes_a_layer_the_identity`, `residual_scale_gradient_matches_finite_differences`, `unit_scales_change_nothing`.
- [x] Device: done one level higher than first planned. A block whose scale is not one runs each branch into a zeroed buffer and folds it into the stream with one `axpby` kernel; its backward pass reads `scale * upstream` (one `axpby`, one cast). A block at one takes the old path untouched, residual add in the GEMM `beta`, so the steady state costs nothing. The scale never enters a mixer or a feed-forward, so Phase 1's new mixers and the MoE need no scale plumbing: `forward_block`, `backward_block` and `decode_block` own it. If a profile of warmup steps ever shows the two extra kernels, thread the factor into the GEMM `alpha` and the `scatter_add_scaled` argument then (marked `ponytail:` at `Gpu::branch`). Test: `residual_scales_on_the_device_match_the_host_or_skips_without_device` (FP32 parity for forward, cached decode and a training step with and without recomputed blocks; BF16 forward and gradient norm).
- [x] Version 5.1.0, `CHANGELOG.md` entry. This crate stays schedule-agnostic. The paper's schedule, which RustingLLM implements, is `alpha(l, t) = min(t / (T * l), 1)` for layer `l` = 1..L, with `T` = 1000 by default.

**Gate G7:** tests green; unit scales cost nothing measurable.

## Phase 8 — Kaze-shape performance and memory

**Effort:** 3 to 5 days. **Depends on:** Phases 2, 4, 5, 6.

**Files:** `examples/bench_kaze.rs`, `examples/vram_probe.rs`, `gpu_model.rs` and `moe.rs` only if the profile demands it, `docs/baseline.md`.

- [ ] **8.1 Full-shape benchmark.** `bench_kaze` builds the exact section 2 model. Matrix: batch x sequence in {4 x 1024, 2 x 2048, 4 x 2048, 2 x 4096}, checkpoint blocks in {0, 2, 4}, optimizer in {Muon with FP32 momentum, Muon with BF16 momentum, 8-bit AdamW}, MTP in {off, depth 2 every second step}. Record tokens per second, MFU, peak VRAM for each cell that fits.
- [ ] **8.2 VRAM accounting.** Extend `vram_probe` to print, for the Kaze shape: weights, gradients, optimizer state, memoized BF16 packs, per-layer caches, Gated DeltaNet chunk states, MTP caches, LM-head chunk. Any line above 500 MiB that is not weights, gradients or optimizer state gets a note on how to shrink it.
- [ ] **8.3 Memory ladder**, applied in this order until 4 x 2048 peaks at or under 10.5 GiB: (1) activation checkpointing at the smallest sufficient block size; (2) free memoized BF16 expert packs after each MoE layer instead of keeping all 13; (3) Muon momentum in BF16 (task 6.6; saves about 1 GiB, costs no throughput); (4) Gated DeltaNet boundary states in BF16; (5) batch 2 with doubled accumulation. Record which rungs were needed.
- [ ] **8.4 MoE at 16 experts, top-4.** From the kernel trace: routed expert GEMM efficiency against dense GEMMs, the host round trip per MoE layer, and permutation kernel time. Roadmap A8 (capacity factor, grouped expert GEMM) is taken only if routed GEMMs run below 60% of dense efficiency; `MoeConfig` is `#[non_exhaustive]` after Phase 0, so it is no longer blocked. Confirm `expert_loads()` works at 16 experts.
- [ ] **8.5 Stability smoke.** 2,000 optimizer steps of the full model on real tokens (RustingLLM `data/kaze/rust_code.u16`, the re-tokenized corpus) at the planned batch, with Muon, MTP and ProRes on: no NaN, `SpikeGuard` never fires after step 200, expert loads after step 500 have a maximum share under 0.15 and no expert under 0.02, gradient norm settles. Then kill and resume once from the checkpoint and confirm the loss curve continues (`RBOPT002` round trip at full size; record save time and file sizes).
- [ ] **8.6 Decode benchmark.** `examples/bench_decode.rs` at the Kaze shape: prompt ingestion tokens per second at 2,048 and 8,192 tokens of context, per-token latency for plain greedy and for self-speculative decode, VRAM for an 8,192-token session. This is the number the "under 80 ms" autocomplete target is judged against.

**Gate G8 (release gate for training):** peak VRAM at or under 10.5 GiB at the chosen batch; at least 3,790 tokens per second with MTP and Muon on (35% MFU less the Muon overhead; target 4,870); the 2,000-step smoke and the resume drill pass.

## Phase 9 — Persistence, documentation, release

**Effort:** 2 to 3 days. **Depends on:** everything above.

- [ ] `parameter_counts()` reproduces the section 2 table exactly: test `kaze_parameter_counts_match_the_plan` with the literal numbers 566,596,736 (no MTP), 584,099,200 (with MTP) and 259,888,256 (active).
- [ ] `weights_needed`, `save_bin` / `load_bin` at every `Precision` the new layers support; F32 and BF16 required. Int8 and int4 return the unsupported-mixer error. Test `a_kaze_tiny_model_round_trips_at_f32_and_bf16`.
- [ ] `to_cuda` / `to_cpu` / `sync_from_device` cover every new parameter and every new device state (test: train two steps on the device, sync, compare with the host copy after the same two steps).
- [ ] ONNX export, `hf.rs` import, quantization, QAT and LoRA reject configs with non-attention mixers with a message naming the mixer. One test each.
- [ ] `README.md`: a "Hybrid models" section with the Kaze builder call below. `roadmap.md`: mark B3 Muon done, add a track entry for mixers with what was measured. `CHANGELOG.md`: the 6.0.0 entry lists every breaking change (`TransformerBlock.attention` to `mixer`, `Optimizer::Muon`, `#[non_exhaustive]` additions, `Decoder` state type, `TotalLoss::mtp_loss`, `RBOPT002`).
- [ ] `cargo doc` clean, `cargo clippy --all-targets --features cuda` clean, the `semver` CI job updated to expect 6.0.0, full test suite green on host and device.
- [ ] Version 6.0.0. RustingLLM's dependency moves to it.

Reference builder call the README documents and RustingLLM's `train.rs` will use:

```rust
let model = TransformerLm::builder()
    .vocab_size(49_152)
    .d_model(1024)
    .n_layers(16)
    .mixers((0..16).map(|layer| if layer % 2 == 0 { MixerKind::GatedDelta } else { MixerKind::Mla }))
    .gated_delta(GatedDeltaConfig { n_heads: 8, key_dim: 96, value_dim: 256, conv_size: 4, gate_rank: 16, chunk: 64 })
    .mla(MlaConfig { n_heads: 8, content_dim: 64, rope_dim: 64, value_dim: 128, kv_rank: 256 })
    .d_ff(4096)
    .moe_d_ff(640)
    .experts(16, 4)
    .moe_layers(3..16)
    .mtp(MtpConfig { depth: 2, mixer: MixerKind::Mla, loss_weight: 0.3 })
    .tie_embeddings(true)
    .max_seq_len(8192)
    .mixed_precision(true)
    .optimizer(Optimizer::muon(1e-3, 0.1))
    .seed(7)
    .build()?;
```

(`#[non_exhaustive]` config structs need constructor functions or `Default` plus field assignment outside the crate; the phase plans pick one form and use it everywhere.)

**Gate G9 — definition of done for this update:** every gate G0 to G8 passed and recorded; the reference builder call compiles and trains from RustingLLM; 5.0.0 checkpoints still load.

---

## 5. Test strategy

Four layers of evidence, in the order they are built:

1. **Finite differences** for every backward, per input and per parameter, on tiny shapes on the host. This is the only check on the hand-derived gradients.
2. **Equivalence tests** that pin a fast form to a slow definition: chunked against sequential Gated DeltaNet; MLA at full rank against plain attention; cached decode against the training forward; self-speculative against greedy.
3. **Device parity**: every kernel and every whole-layer path against the host reference, in FP32 (tight) and mixed precision (loose), skipping cleanly without a GPU.
4. **Learning checks**: short real-text runs recorded in `docs/baseline.md` (hybrid against attention on the host; FP32 against mixed precision; Muon against AdamW; the 2,000-step smoke).

A phase is not done on layer 1 to 3 alone. Gradients can be exactly right for a layer that learns badly because of initialization or scaling; layer 4 is what catches that before a multi-week run does.

## 6. Risks

| Risk | Likelihood | Effect | Answer |
|---|---|---|---|
| Hand-derived Gated DeltaNet backward is wrong somewhere | High at first | Wrong gradients | Primitive-level finite-difference tests (3.1) before the composed test (3.4); the sequential form as an independent second definition |
| FP32 error in the triangular solve at chunk 64 | Medium | Noisy gradients, unstable training | Ratios `gamma_t / gamma_i <= 1` only; stability test under strong decay; chunk size is config, 32 is the fallback |
| Chunk kernels are slow (many small problems, sequential scan) | Medium | Below the 35% MFU floor | Budget says they are 15% of the layer's arithmetic; profile first; tensor-core scan GEMMs are the reserved optimization |
| 584M parameters do not fit with activations at 4 x 2048 | Medium | Smaller batch, slower run | Phase 0 measures this before any new code; memory ladder in 8.3 |
| Hybrid learns worse than plain attention at this scale | Low to medium | The whole architecture is in question | Host learning check (3.6) early; mini-scale probe after G4; explicit stop point before Phases 5 to 7 |
| MoE with 16 experts routes badly or runs inefficiently | Medium | Dead experts or lost throughput | `expert_loads()` in the smoke run; A8 unblocked if the trace asks for it |
| Muon gives no gain, costs too much per step, or does not fit in memory | Medium | The run falls back to 8-bit AdamW | Muon is built regardless, for later models; BF16 momentum closes the memory gap; 8-bit AdamW already works and stays the fallback for this run |
| The refactor breaks an unrelated model family | Low | Regressions outside the LM | Phase 1 is behavior-neutral with a pinned-logits test; the full suite runs at every gate |
| Scope: five to seven weeks of framework work before the model trains | Certain | Calendar | Phases 2, 3 and 6 are parallel; G4 is an early decision point |

## 7. Order and effort

```
Phase 7 (ProRes) ─ release 5.1.0 ─ Kaze-T-v0.1 trains on it

Phase 0 ─ Phase 1 ─┬─ Phase 2 (MLA) ───────────┬─ Phase 5 (MTP) ─┐
                   ├─ Phase 3 (GDN CPU) ─ Phase 4 (GDN CUDA) ─────┼─ Phase 8 ─ Phase 9
Phase 0 ─────────────── Phase 6 (Muon) ───────────────────────────┘
```

Phase 7 is first and alone, on the 5.0 code, for Kaze-T-v0.1. Phases 0 to 6, 8 and 9 are the v0.2 work; the branch `kaze-6.0` starts from 5.1.0.

| Phase | Effort (working days) |
|---|---|
| 0 Baseline and envelope | 1-2 |
| 1 Mixer dispatch | 2-3 |
| 2 MLA | 4-6 |
| 3 Gated DeltaNet, CPU | 5-7 |
| 4 Gated DeltaNet, CUDA | 7-12 |
| 5 MTP and self-speculative decode | 3-5 |
| 6 Muon | 4-5 |
| 7 ProRes (first, for v0.1) | 1 |
| 8 Performance and memory | 3-5 |
| 9 Persistence, docs, release | 2-3 |
| **Total, done serially** | **32-49** |

These are estimates, not measurements. The critical path is 0, 1, 3, 4, 8, 9.

## 8. What RustingLLM receives

When G9 passes, RustingLLM can rely on:

- `MixerKind`, `MlaConfig`, `GatedDeltaConfig`, `MtpConfig` and the builder methods `.mixers`, `.mla`, `.gated_delta`, `.mtp`.
- `Optimizer::muon(lr, weight_decay)`, usable with `set_8bit_optimizer_state` for the Adam group and `set_bf16_muon_momentum` for the Muon group. This is the Kaze-T-v0.2 default.
- `TotalLoss::mtp_loss`, `set_mtp_loss_weight`, `set_mtp_every`, `set_residual_scales`.
- `generate_self_speculative`, and `Decoder` / `BatchDecoder` working unchanged over hybrid models.
- Measured tables in `docs/baseline.md` for the Kaze shape: tokens per second, MFU, VRAM per setting, decode latency, Muon overhead, MTP cost.

## References

- Gated Delta Networks: Improving Mamba2 with Delta Rule — https://arxiv.org/abs/2412.06464
- Parallelizing Linear Transformers with the Delta Rule over Sequence Length (DeltaNet, the WY chunk form) — https://arxiv.org/abs/2406.06484
- DeepSeek-V2 (multi-head latent attention) — https://arxiv.org/abs/2405.04434
- DeepSeek-V3 (multi-token prediction) — https://arxiv.org/abs/2412.19437
- Muon is Scalable for LLM Training — https://arxiv.org/abs/2502.16982
- Progressive Residual Warmup for Language Model Pretraining — https://arxiv.org/abs/2603.05369
