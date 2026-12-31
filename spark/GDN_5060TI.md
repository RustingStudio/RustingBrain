# Grouped Spark 500M training on the RTX 5060 Ti

This report covers `30c1aaa`. See the [subsequent wider projection measurements](PROJECTION_5060TI.md) for the updated kernels, memory use and FP8 modes.

**7,367 input positions/s on optimized FP8 versus 6,631 on the previous FP8 code (+11.1%)** across two 50-update trials per build. The fastest individual trial reached 7,497/s. Neither reached 10,000/s. The new build reduced mean step time from 2,471 to 2,224 ms. Reaching the target still requires removing about 586 ms (26.3%) per update.

For this synthetic fixture on an otherwise available 16 GB card, use `SPARK_FP8=all`, `--reuse-weights --group-rows 3072 --group-checkpoints 0`. The peak observed during the two new FP8 runs was 15,068 MiB. Keep BF16 as the default until private validation covers the gradient spikes below. Start any private-pack probe with [2,048 rows and the paused-checkpoint procedure](FIT500.md#experimental-fp8-on-a-single-rtx-5060-ti). Individual fragments can exceed a grouping cap.

## Sustained comparison

[Per-step data](gdn_fit500_steps.csv) include warmups. Each process used five warmups followed by 50 timed updates, 819,200 timed input positions, 817,280 valid targets, 600 grouped batches and 851,470 padded rows. Training used eight synthetic 2K windows per update, seed 2020, Adam8, MTP off, and identical flags and groupings. All six runs had matching per-step counts. No production data was used.

The previous binary was built at `7108dc3`, identical in executable source to `main` at `6a90f11` (only benchmark documentation and data differ). The updated build is `30c1aaa`. Each trial was a separate release process on Windows, NVIDIA driver 621.47, CUDA 13.1. Trial 1 ran new FP8, previous FP8, new BF16. Trial 2 reversed the FP8 order. A desktop workload varied during the session. The new pooled rate was 3.7% above the historical [7,104.6/s FP8 result](FP8_5060TI.md).

| Build and compute | Trial | Inputs/s | Wall s | Pool / card MiB | Train LM | Mean / peak norm | Held-out LM at 55 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous FP8 | 1 | 6,461.7 | 126.779 | 13856 / 15050 | 9.509671 | 2.321 / 8.166 | 9.171108 |
| Previous FP8 | 2 | 6,809.7 | 120.299 | 13856 / 15198 | 9.512966 | 2.696 / 12.062 | 9.172422 |
| New FP8 | 1 | 7,241.5 | 113.126 | 13824 / 15048 | 9.512841 | 3.107 / 18.741 | 9.176872 |
| New FP8 | 2 | 7,497.4 | 109.264 | 13824 / 15068 | 9.510325 | 2.277 / 17.304 | 9.171808 |
| New BF16 | 1 | 6,070.4 | 134.950 | 12928 / 14118 | 9.512177 | 3.119 / 23.597 | 9.176561 |
| New BF16 | 2 | 6,037.1 | 135.694 | 12960 / 14203 | 9.512501 | 2.603 / 9.696 | 9.174245 |

Rates divide total timed inputs by total training wall time. Timings include memory lookup, forward, backward, clipping and both optimizers. Validation, startup, checkpoint I/O and warmup are excluded. VRAM is the CUDA pool high-water mark and whole-card memory sampled every 500 ms with `nvidia-smi`. Desktop use is included and samples can miss brief peaks. Train LM and pre-clip norm are means over timed updates. Peak norm covers warmup too.

### Quality and variability

The new build with BF16 averaged 6,054/s. FP8 was 21.7% faster on the same code. The comparison below uses a common BF16 evaluation on four fixed synthetic windows. The number of input positions includes warmup.

| Update | Inputs | New FP8 trials 1 / 2 | New BF16 trials 1 / 2 |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 9.791144 / 9.791144 | 9.791144 / 9.791144 |
| 5 | 81,920 | 9.777505 / 9.778505 | 9.777684 / 9.777445 |
| 30 | 491,520 | 9.477250 / 9.474114 | 9.475288 / 9.479296 |
| 55 | 901,120 | 9.176872 / 9.171808 | 9.176561 / 9.174245 |

Every recorded loss and norm was finite. The new FP8 runs had higher peak gradient norms than the previous FP8 runs. BF16 also showed spikes. All 300 timed updates exceeded the existing clipping threshold of 1 before clipping. The average final new FP8 loss was 9.174340, 0.002575 higher than the previous FP8 average. The two new FP8 trials alone differed by 0.005064. These short synthetic runs cannot establish equal convergence or time to a target loss on private data. Repeat the matched-token comparison on the training pack and inspect pre-clip norms before enabling this in production.

## What changed

On the original code, Gated DeltaNet (GDN) took 1,046.5 ms of a 2,456.9 ms profiled update (42.6%). The previous [FP8 work](FP8_5060TI.md) sped up the FFN. These changes target the next largest costs in RustingBrain.

- Specialize complete 64-row chunks within variable-length sequences on SM 12.0. Scan and state-gradient order are preserved. The partial chunk retains its exact length, including masks. The backward pass processes independent full chunks and tails separately, using the original state strides.
- On full Spark chunks, a warp shares one split TF32 operand across adjacent output tiles. The gradient of log decay reads the lower triangle saved by the forward pass. It contains the decayed QK product already. This changes rounding and atomic addition order. The three tensor-core products, FP32 state and FP32 accumulation remain.
- With `--reuse-weights`, assemble GDN weights once per layer per optimizer update. Reuse BF16 operands for the 1,280-wide mixed-precision QKV and output projections. The previous mixed cuBLAS path used BF16 computation with FP32 storage. Activations at the projection outputs and all accumulated gradients stay FP32. GDN does not use FP8.
- Feed the packed gradient slices directly to the existing signed gradient add. Release each projected output after the residual add and widen the saved normalized input on demand. The fragment cache is dropped before clipping and stepping. No new checkpoint state.

## Where the time went

Separate `SPARK_STEP_PROFILE=3` runs, FP8 all, 3,072 rows, identical step 3 (16,384 inputs, 16,346 targets, 12 batches and 17,048 padded rows). Model and GDN spans are CUDA stream events. Lookup, optimizer and update wall time use the host clock. CUDA events are resolved after the update. Nested measurements overlap. In particular, state gradients are included in chunk backward and the weight assembly timer excludes the new BF16 packing step.

| Stage, ms | Before | After |
| --- | ---: | ---: |
| Whole update, wall | 2456.9 | 2355.9 |
| GDN forward + backward | 1046.5 | 840.8 |
| GDN projections within that total | 357.1 | 241.3 |
| GDN chunk backward | 338.0 | 290.6 |
| GDN state gradient within chunk backward | 91.5 | 109.2 |
| GDN scan | 60.5 | 57.1 |
| Assemble GDN weights | 42.2 (288 calls) | 1.7 (10 calls) |
| Add GDN gradients | 37.5 | 26.8 |
| FFN forward + backward | 641.8 | 670.0 |
| Attention forward + backward | 227.0 | 246.8 |
| MLA forward + backward | 188.2 | 206.9 |
| LM head | 60.9 | 64.2 |
| Lookup and memory gradient | 35.3 | 41.4 |
| Optimizers with synchronization | 49.6 | 54.0 |

The GDN saving exceeded the wall-time saving in this pair. Several other stages took longer, including the state-gradient subphase. A single instrumented step cannot establish a sustained speedup. At 10,000 inputs/s the whole update would have to finish in 1,638.4 ms. GDN and FFN alone occupied 1,510.8 ms in the new trace, leaving only 127.6 ms for attention, MLA, the head, optimizer and all other work. Improving FP8 packing in isolation would leave much of that gap untouched.

## Reproduce

Run from the repository root in a new PowerShell session with CUDA 13.1 on PATH. Use a fresh output directory for each build. Device 0 here is an RTX 5060 Ti 16 GB. The fixture generates data in memory and needs no training pack.

```powershell
$env:RAYON_NUM_THREADS = '6'
Remove-Item Env:SPARK_FP8, Env:SPARK_FP8_PROFILE, Env:SPARK_STEP_PROFILE, Env:SPARK_ADAM8_RMS -ErrorAction SilentlyContinue
cargo build --manifest-path spark/Cargo.toml --release --locked --features cuda --bin bench_fit500 --bin verify_fp8
$bench = 'spark/target/release/bench_fit500.exe'
$gpu = @('--gpu', '--gpu-device', '0', '--gpu-memory-budget-mib', '12500')
$group = @('--reuse-weights', '--group-rows', '3072', '--group-checkpoints', '0')
& spark/target/release/verify_fp8.exe
& $bench @gpu @group --warmup 5 --steps 50 --output bf16.csv
$env:SPARK_FP8 = 'all'
& $bench @gpu @group --warmup 5 --steps 50 --output fp8.csv
& $bench @gpu @group --warmup 2 --steps 3 --roundtrip-dir ./resume-check --output resume.csv
$env:SPARK_STEP_PROFILE = '3'
& $bench @gpu @group --warmup 2 --steps 1 --output trace.csv
Remove-Item Env:SPARK_STEP_PROFILE
```

For the previous FP8 throughput result run the FP8 command on `6a90f11`. For the previous stage timings use `aaadb63`, which adds instrumentation only. For the shorter experiments use `--warmup 2 --steps 5` and the row cap in the table. Use `SPARK_FP8_PROFILE=3` in a separate process for [fine-grained FP8 timing](FP8_5060TI.md). `SPARK_STEP_PROFILE` takes precedence for the selected update.

## Short experiments

Each row adds the indicated change to the preceding implementation. FP8 all, 16,384 inputs/update, two warmups and five measured updates. The 2,560 row cap left room for testing the intermediate cache. These are exploratory runs. Some overlapped low-priority builds, and small differences can be noise.

| Change | Row cap | Inputs/s | Pool / sampled card MiB |
| --- | ---: | ---: | ---: |
| Baseline with profiler off | 2560 | 6,658.5 | 12480 / 13836 |
| Complete chunks in ragged sequences | 2560 | 6,515.3 | 12480 / 13765 |
| GDN cache and gradient views | 2560 | 6,939.7 | 12736 / 14016 |
| BF16 projection operands | 2560 | 7,010.6 | 12768 / 14149 |
| Shorter activation lifetimes | 2560 | 7,085.3 | 12512 / 13751 |
| Paired tiles and saved decay products | 2560 | 7,109.8 | 12544 / 13788 |
| Same settings, larger cap | 3072 | 7,185.3 | 13664 / 14866 |

The intermediate cache at 3,072 rows tripped a local memory guard with 759 MiB free. That incomplete run is excluded. Releasing duplicate activations restored enough headroom to test the larger cap. Monitor actual free memory, since the pool budget does not cap total card use.

## Numerical checks

The CUDA tests exercise complete and partial chunks at lengths 128, 129, 127 and 35 with padding. They compare the forward output, input gradients and parameter gradients to the host. A separate exact-product test uses binary fractions for both projection shapes, a ragged 17-row input, accumulated weight gradients, and both overwrite and add for input gradients. These passed on GPU 0, as did mixed-precision host tracking, checkpointed hybrid parity and `verify_fp8`.

One existing FP32 test remains red. `gpu_model::tests::a_gated_delta_train_step_on_the_device_matches_the_host_or_skips_without_device` reported parameter `17[136]` = -0.20186129 on device versus -0.2000069 on host after two Adam steps (tolerance 0.001). An independent checkout of unmodified `6a90f11` gave the identical mismatch. Local experiments replacing tiny tensor-core products with scalar FP32 or FMA did not fix it and are excluded. No tolerance changed.

```powershell
Remove-Item Env:SPARK_FP8 -ErrorAction SilentlyContinue
cargo test --locked --lib --features cuda,spark12 -- gpu_gated_delta:: gated_delta_mixed_precision_step a_gated_delta_train_step_on a_checkpointed_hybrid_step --test-threads=1
```

The release Spark suite passed 36 tests. Three two-GPU tests were then run explicitly on both cards for each transport. The private-pack fixture was unavailable. The FP8 round trip reloaded update 2 with a synthetic held-out loss delta of 0.00000000, then completed three further updates. The checkpoint format is unchanged.

```powershell
$env:RAYON_NUM_THREADS = '2'
cargo test --locked --release --manifest-path spark/Cargo.toml --features cuda --lib --bins -- --test-threads=1
$env:SPARK_ADAM8_RMS = '1'
$env:SPARK_SMALL_BUCKETS = '1'
foreach ($wire in 'host','pipeline','bf16') {
    $env:RB_TEST_TRANSPORT = $wire
    cargo test --locked --release --manifest-path spark/Cargo.toml --features cuda --lib -- --ignored --test-threads=1
}
```
