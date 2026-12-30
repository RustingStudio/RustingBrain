# SparkV1.2 training on one or two CUDA devices

See the [updated 200M and 500M benchmarks](DUAL_GPU_BENCH.md) for the opt-in CUDA pipeline, BF16 gradient transfers, workload tuning and repeated single-device controls. The 8K paired test there uses two windows. The curriculum still runs its single 8K window on the primary.

In the original host-reduction comparison, **GPU 0 alone was fastest**. The RTX 5060 Ti measured 11,020 positions/s at 2K, 9,974 at 4K and 8,489 at 8K. At the best tested settings the 122,070 updates project to **26.3 hours single** or **30.5 hours dual with single 8K**. These estimates weight the three lengths by 95,000, 15,000 and 12,070 updates. Allow extra time for checkpoints, pack verification, evaluation and phase changes. No private training job was started.

## PowerShell from the repository root

Use Rust stable and the [CUDA setup](../INSTALL_CUDA.md). For this Windows test the following session-local path supplied the missing DLLs. Skip these two lines if cuBLAS and NVRTC are already available. No driver installation or persistent environment change is involved.

```powershell
if (!(Test-Path "$env:TEMP\rb-cuda131\nvidia\cu13\bin\x86_64\nvrtc64_130_0.dll")) { python -m pip install --no-deps --target "$env:TEMP\rb-cuda131" nvidia-cuda-nvrtc==13.1.115 nvidia-cuda-runtime==13.1.80 nvidia-cublas==13.2.1.1 }
$env:PATH = "$env:TEMP\rb-cuda131\nvidia\cu13\bin\x86_64;$env:PATH"
```

Build and check placement. The dry run without a data directory checks the bundled plan only. The Python smoke script uses temporary synthetic data and cleans up its own generations. Allow at least 6 GB of temporary storage for smoke and 9 GB for a rotating training run.

```powershell
$env:RAYON_NUM_THREADS = '6'
cargo build --locked --release --manifest-path spark/Cargo.toml --features cuda
$train = '.\spark\target\release\curriculum.exe'
& $train --dry-run --devices '0,1' --micro '2,2' --blocks '0,0' --long-blocks 8
python spark/smoke_multi.py --devices '0,1'
cargo test --locked --release --manifest-path spark/Cargo.toml
cargo test --locked --release --manifest-path spark/Cargo.toml --features cuda
cargo test --locked --release --manifest-path spark/Cargo.toml --features cuda --lib two_cuda_devices -- --ignored --nocapture
```

The following commands require the owner's immutable private directory in `SPARK_DATA`. Verification checks every file in [SHA256SUMS](plan/SHA256SUMS), including the exact bytes of the private schedule, development packs and tokenizer. The runner repeats verification on every private launch. Use a fresh run directory for a new pilot.

```powershell
& $train --data $env:SPARK_DATA --verify-only
$run = 'spark/runs/spark12-curriculum'
& $train --data $env:SPARK_DATA --output $run --devices '0,1' --micro '2,2' --blocks '0,0' --long-blocks 8 --transport host --max-steps 10
& $train --data $env:SPARK_DATA --output $run --devices 0 --eval-only --eval-windows 1
```

For the full run, choose **one** continuation. Either command resumes the same pilot and safely resumes subsequent interruptions. To stop at the preview, append `--max-steps 25000`. Removing the limit on the next resume continues at the cursor. To start from scratch, omit `--resume` and supply an empty output directory.

```powershell
# Fastest measured schedule
& $train --data $env:SPARK_DATA --output $run --resume --devices 0 --micro 2 --micro-4k 1 --blocks 0 --long-blocks 8
# Dual 2K and 4K, primary-only 8K
& $train --data $env:SPARK_DATA --output $run --resume --devices '0,1' --micro '2,2' --blocks '0,0' --long-blocks 8 --transport host
```

The first CUDA-visible ordinal is the primary. Check the printed names and UUIDs if visibility changes. `--split 3 --micro '2,1'` selects 3+1 at 2K. The default split is 2+2. At 4K each card gets one whole window. The single-card 4K microbatch defaults to one. At 8K the primary takes exactly one window, then broadcasts weights, moments and routing state before the next dual update. `--budget` guards persistent state only. Use `--blocks 16 --long-blocks 16 --micro 1` for more activation headroom.

Ctrl+C requests a stop at the next completed update. The default save interval is 500 updates. Each `step-*` directory holds F32 weights, Adam state, lookup values and accumulators, and a manifest with SHA-256 checksums, configuration, plan, input hashes, thresholds, counter and next position in the permutation. The runner verifies the staged files, writes the manifest last and publishes by directory rename. It retains the previous generation. A corrupt newest generation fails closed. For recovery, copy the previous complete generation directory into a fresh output root and resume there. Only use one writer per output. The original `pretrain` CLI and its file format remain separate.

## Measurements

Windows 11 Pro, WDDM driver 621.47, CUDA driver API 13.5, CUDA 13.1 runtime wheel, NVRTC 13.1 and cuBLAS 13.2.1. The desktop was active. CUDA peer access was false both ways. Pinned 64 MiB buffers copied 16 times per direction measured the following bandwidth. PCIe widths are observed under load. The WDDM topology matrix was unavailable.

| CUDA ID | GPU and UUID | Bus and link | SM | Initial free MiB (SMI) | H→D / D→H GB/s |
|---|---|---|---|---:|---:|
| 0 | 5060 Ti · 9d05cd54-ca21-ee45-f438-0b3f9ac7d44c | 01:00.0 Gen5 ×8 | 120 | 13,113 | 26.65 / 10.30 |
| 1 | 3060 · 7091938b-bbac-95c8-2d14-bcc7e93f081a | 84:00.0 Gen4 ×4 | 86 | 11,880 | 6.57 / 6.52 |

Each row used seed 2020, the full 199,423,328-parameter model, 60,007,168 lookup values, 8,192 input positions, mixed precision, three warmup updates and 30 timed updates. The synthetic stream is identical by step and length. Wall time includes input generation, lookup, backward, reduction, clipping and synchronized AdamW. Sync includes transfer, host reduction and norm checks. Lookup can overlap worker execution. The memory column is the CUDA allocator's peak reservation in MiB per active GPU. Driver, display and non-pool allocations are additional. Ratios compare with the fastest single device at each length. These are short local measurements under varying desktop load.

| Length | GPU / split | Micro | Blocks | Wall ms | Lookup ms | Transfer ms | Sync ms | Peak MiB | Positions/s | Ratio |
|---|---|---|---|---:|---:|---:|---:|---|---:|---:|
| 2K | 0 | 2 | 0 | 743.39 | 19.12 | 0 | 10.76 | 8896 | 11020 | 1.00 |
| 2K | 0 | 1 | 0 | 818.31 | 22.73 | 0 | 11.81 | 6240 | 10011 | 0.91 |
| 2K | 1 | 2 | 0 | 1105.21 | 19.41 | 0 | 10.61 | 8896 | 7412 | 0.67 |
| 2K | 1 | 1 | 0 | 1211.90 | 22.29 | 0 | 11.00 | 6240 | 6760 | 0.61 |
| 2K | 2+2 | 2,2 | 0 | 888.83 | 20.79 | 259.38 | 321.76 | 8896/8896 | 9217 | 0.84 |
| 2K | 2+2 | 1,1 | 0 | 965.94 | 23.64 | 248.77 | 330.15 | 6208/6208 | 8481 | 0.77 |
| 2K | 3+1 | 2,1 | 0 | 929.94 | 22.28 | 246.83 | 320.63 | 8896/6176 | 8809 | 0.80 |
| 2K | 3+1 | 1,1 | 0 | 952.17 | 22.73 | 250.66 | 316.88 | 6240/6176 | 8604 | 0.78 |
| 4K | 0 | 1 | 0 | 821.33 | 23.31 | 0 | 11.10 | 8832 | 9974 | 1.00 |
| 4K | 1 | 1 | 0 | 1198.55 | 21.71 | 0 | 11.25 | 8864 | 6835 | 0.69 |
| 4K | 1+1 | 1,1 | 0 | 923.93 | 22.34 | 248.88 | 313.55 | 8800/8832 | 8866 | 0.89 |
| 8K | 0 | 1 | 8 | 964.98 | 21.14 | 0 | 11.00 | 10240 | 8489 | 1.00 |
| 8K | 0 | 1 | 5 | 1000.85 | 26.79 | 0 | 13.62 | 12416 | 8185 | 0.96 |
| 8K | 1 | 1 | 10 | 1489.58 | 23.84 | 0 | 11.45 | 8480 | 5500 | 0.65 |
| 8K | 1 | 1 | 12 | 1545.34 | 22.72 | 0 | 10.88 | 7456 | 5301 | 0.62 |

```powershell
$bench = '.\spark\target\release\bench.exe'
& $bench --devices '0,1' --length 2048 --split 2 --micro '2,2' --blocks 0
& $bench --devices '0,1' --length 2048 --split 3 --micro '2,1' --blocks 0
& $bench --devices '0,1' --length 4096 --blocks 0
& $bench --devices 0 --length 8192 --blocks 8
```

The workers returned 4,094 + 4,094 predictions for 2+2 and 6,141 + 2,047 for 3+1. Both replicas have to send and receive almost 798 MB of FP32 gradients each update. The 3060 link alone needs about 244 ms for that round trip. NCCL was unavailable here. On a compatible installation build with `--features nccl` and select `--transport nccl` to sum CUDA tensors there and host tensors on the CPU. That path was compile-checked only.

## What changed

The tested base was `7664358` on `main`. The implementation is in the local working tree on `spark-multi-gpu`. The Cargo manifests and locks keep Spark's path dependency and enable optional NCCL. The root library exposes [gradient exchange](../src/multi_gpu.rs) through `src/lib.rs`. Changes in `cuda_training.rs`, `cuda_flash.rs` and `cuda_gated_delta.rs` bind cached contexts and compile training modules per ordinal for the device's supported architecture. `gpu_transformer.rs` exposes the existing FP32 scaling kernel. Each replica owns its stream, cuBLAS handle and buffers. Device training state never moves to a different worker thread.

The [trainer](src/parallel.rs) walks the same parameter list as AdamW. The tied embedding is one tensor. Repeated blocks accumulate into their own slots, unused device buffers are zeroed, and host norms, gates, routers and fusion gradients travel in the same fixed order. The loss is already averaged over predicted tokens. If microbatch sizes change, the old gradient sum is rescaled by the previous prediction count divided by the new count. The final local factor is the last count divided by the global count. Reduction precedes the single clipping decision. Both replicas use the primary's scale. An overflow or worker error invalidates the group, discards pending lookup gradients and prevents publication. A CUDA error during the optimizer itself requires restarting from the last published generation.

In `transformer.rs` the opt-in policy treats each window as a logical routing microbatch. The mandatory stack uses its own residuals. The optional pass selects using each window's quantile during the first 100 windows, then the update's initial threshold. Exited rows remain visible. Backward uses the saved selections. The coordinator replays the individual quantiles in global order after a successful update, with momentum 0.99 after warmup. This differs from the original CLI's immediate threshold movement between forwards. The shared `ngram_memory.rs` tables are read before any update. Gradients are multiplied by the number of windows per physical batch, merged by row and stepped once at five times the current dense rate. A zero-rate Adagrad step still changes accumulators, so `pretrain.rs` also uses explicit discard on overflow.

The [runner](src/bin/curriculum.rs) uses [fixed settings](src/run.rs), [bounded token files](src/tokens.rs), [plan checks](src/plan.rs) and [generation handling](src/generation.rs). The global order is rebuilt from the locked StdRng implementation with seed 2020 XOR slice index. The manifest stores that seed and the next shuffled window. There is no dropout or random routing in this configuration. The [benchmark](src/bin/bench.rs) and [smoke script](smoke_multi.py) only generate synthetic input.

## Verification and limits

The [compact parity fixture](src/parallel/tests.rs) keeps the 16K tied vocabulary, direct first pass, repeated gated delta and MLA blocks, attention and two lookups. The table gives maximum absolute differences over four clipped updates versus the corresponding one-device run. Parentheses give the test limits. Counters agreed exactly at 4, 6, 7 and 11. The mixed-precision restart comparison gave maximum weight, first-moment and second-moment differences of 1.14e-13, 9.32e-10 and 4.37e-11.

| Quantity | FP32, 0 then 1 | Mixed, 1 then 0 |
|---|---:|---:|
| Loss | 9.54e-7 (1e-4) | 3.86e-5 (0.02) |
| Pre-clip norm | 1.19e-7 (0.003) | 7.97e-4 (0.4) |
| Dense gradient | 8.20e-8 (0.001) | 1.64e-3 (0.2) |
| Weight | 1.49e-8 (5e-6) | 4.25e-7 (5e-6) |
| First moment | 6.98e-10 (1e-5) | 1.23e-5 (0.001) |
| Second moment | 9.09e-12 (1e-6) | 9.37e-8 (0.0001) |
| Lookup value | 0 (5e-6) | 1.19e-7 (5e-5) |
| Threshold | 0 (1e-5) | 4.14e-6 (0.001) |

These are compact-model bounds. Different GEMMs, atomic addition order, reduced precision and routing near a cutoff can change the full-size trajectory. In the 2K microbatch-two runs, single versus dual loss was 9.770970 versus 9.770996 on update 1 and 9.780135 versus 9.780186 on update 33. Pre-clip norms were 1.87674 versus 1.69549 and 1.62975 versus 1.61715. Full-size tensor-by-tensor equivalence and long-run convergence remain unverified.

Both original 8K smoke runs passed using Git Bash with LF input and `python` on Windows. The new full-size synthetic run stopped at update 2 on a Windows console break, resumed at 8K, resynchronized for dual 2K and evaluated 2,047 held-out predictions with mean loss 9.770045. The four worker count pairs were 4094/4094, 4095/4095, 8191/0 and 4094/4094. Duplicate and invalid IDs failed, and reversing CUDA visibility reversed the reported UUIDs. Spark passed 21 regular tests in each build plus the explicitly enabled two-CUDA test, including injected overflow and worker failure. CPU tests also cover timeouts, uneven final microbatches, collisions, schedule bounds and corrupt checkpoints.

The repository-wide debug library suites retain failures reproduced on the untouched base. `cargo test --locked --lib --features spark12` passed 754 and failed two exact-value checks (`a_6_0_checkpoint_loads_unchanged` and `hidden_is_the_a3_model`). With CUDA the 1 MiB `load_json_fits_a_small_thread_stack` test aborts on Windows. Running `cargo test --locked --lib --features cuda,spark12 -- --test-threads=1 --skip load_json_fits_a_small_thread_stack` passed 929 with four failures, adding the gated-delta and reduced-precision shape comparisons. A checkpointed routing test also failed once in the concurrent suite and passed in the serial run. Strict root CUDA Clippy reported six existing `manual_is_multiple_of` lints in `cuda_image.rs` and `gpu_shape.rs`. Private packs were unavailable, so their hashes, private pilot and full curriculum have yet to be exercised.
