# Spark 500M projection and kernel benchmarks on the RTX 5060 Ti

See the [later GDN and FFN results and throughput model](THROUGHPUT_5060TI.md) for updated measurements. The figures below describe the earlier revision.

**8,883 input tokens/s** across two 50-update trials of FP8 `wide`, or 8,862 valid next-token targets/s. The previous PR head achieved 7,923 inputs/s in the same session (+12.1% for the new configuration). On the existing `all` setting alone, throughput improved to 8,607 (+8.6%). The BF16 control reached 6,848 (+29.7% for `wide`). The two `wgrad` trials averaged 8,776 inputs/s.

For this synthetic fixture on an idle 16 GB card, use `SPARK_FP8=wide` with `--reuse-weights --group-rows 3072 --group-checkpoints 0`. Keep BF16 as the default. Before any private run, use the [paused-checkpoint procedure](FIT500.md#experimental-fp8-on-a-single-rtx-5060-ti) starting at 2,048 rows. Real fragments can exceed a grouping cap and the measured peak of 14,959 MiB includes desktop memory.

**The 10,000/s target was still open at this revision.** At 16,384 inputs/update, reaching it requires reducing mean step time from 1,844.4 to 1,638.4 ms (206.0 ms, or 11.2% less time). The entire profiled GDN chunk backward takes 199 ms. Even eliminating that operation would leave a gap. The next experiments should target both GDN and the FFN, especially the repeated conversion and separate gradient writes in backward. This measurement does not establish a hardware ceiling.

## Matched trials

[Per-step CSV](projection_fit500_steps.csv) includes every warmup. Each fresh Windows release process used GPU 0, an RTX 5060 Ti 16 GB with NVIDIA 621.47, CUDA 13.1 and six Rayon threads. Each trained on synthetic 2K fragments using seed 2020, Adam8, MTP off, weight reuse, a 3,072 padded row cap and zero activation checkpoints. All runs used the same eight windows per update. Each step's input, target, fragment, batch and padded-row counts matched across all trials.

Five warmups preceded 50 timed updates per process, giving 819,200 timed inputs, 817,280 valid prediction targets, 1,920 fragments, 600 groups and 851,470 padded rows. Rates divide total timed inputs by total training wall seconds, including token generation, memory lookup, forward, backward, clipping, both optimizers and synchronization. Startup, evaluation and checkpoint I/O are excluded. The pool peak and sampled whole-card VRAM are in MiB. Card readings include desktop usage and can miss peaks between 500 ms samples.

Rows are in run order. **Previous** is the previous PR head `99dea03`. **Interim** is `5863a53` with the optimized kernels and the original cuBLASLt workspace preference. **New** is `0112f2d` with the updated FP8 plan search. The BF16 path is identical between interim and new. The two new FP8 modes have two long trials each. Controls with one trial are more sensitive to desktop conditions. The [historical 7,367/s](GDN_5060TI.md) was measured in a different session.

| Build and mode | Trial | Inputs/s | Wall s | Pool / card | Train LM | Mean norm | Peak warm / timed norm | Held-out LM at 55 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Interim wide | 1 | 8,703.4 | 94.124 | 13664 / 14797 | 9.510777 | 2.461 | 18.316 / 5.986 | 9.166853 |
| Previous all | 1 | 7,923.1 | 103.394 | 13824 / 14941 | 9.510735 | 2.316 | 12.658 / 8.364 | 9.173242 |
| Interim bf16 | 1 | 6,847.8 | 119.630 | 12640 / 13754 | 9.509443 | 2.319 | 5.601 / 4.903 | 9.169345 |
| Interim all | 1 | 8,434.5 | 97.125 | 13536 / 14674 | 9.511854 | 2.395 | 12.018 / 5.819 | 9.174530 |
| Interim wgrad | 1 | 8,586.1 | 95.410 | 13568 / 14723 | 9.510071 | 2.339 | 5.369 / 4.671 | 9.172841 |
| Interim wide | 2 | 8,712.7 | 94.024 | 13728 / 14893 | 9.515822 | 2.907 | 4.769 / 8.377 | 9.177034 |
| New wide | 1 | 8,889.1 | 92.158 | 13696 / 14891 | 9.511601 | 2.621 | 5.676 / 7.472 | 9.170242 |
| New wgrad | 1 | 8,770.6 | 93.403 | 13568 / 14812 | 9.512106 | 2.511 | 3.199 / 7.315 | 9.173120 |
| New all | 1 | 8,607.2 | 95.176 | 13600 / 14816 | 9.512190 | 2.661 | 4.150 / 9.258 | 9.177966 |
| New wgrad | 2 | 8,781.8 | 93.284 | 13568 / 14843 | 9.509275 | 2.349 | 7.960 / 5.104 | 9.172555 |
| New wide | 2 | 8,876.7 | 92.286 | 13696 / 14959 | 9.509826 | 2.535 | 6.003 / 5.553 | 9.171040 |

### Training and numerical checks

Train LM and pre-clip gradient norms are means over timed updates. The peak columns separate five warmups from 50 timed updates. Across these runs all recorded losses and norms were finite. Every timed gradient norm exceeded the unchanged clipping threshold of 1. This makes the pre-clip values important for interpreting these runs.

Held-out LM uses four fixed synthetic windows with FP8 disabled. Inputs here include warmups. The tiny change in initial loss between previous and interim (9.79114389 to 9.79113579) appeared with the GPU memory gate. Gradient reductions can vary across restarts.

| Update | Inputs | BF16 | New wgrad trials 1 / 2 | New wide trials 1 / 2 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 9.791136 | 9.791136 / 9.791136 | 9.791136 / 9.791136 |
| 5 | 81,920 | 9.777627 | 9.777491 / 9.778047 | 9.778023 / 9.777873 |
| 30 | 491,520 | 9.472812 | 9.476979 / 9.472595 | 9.479098 / 9.473801 |
| 55 | 901,120 | 9.169345 | 9.173120 / 9.172555 | 9.170242 / 9.171040 |

The new `wide` average at update 55 was 9.170641, 0.001296 above BF16. The `wgrad` average was 9.172837. In the new trials, pre-clip norms exceeded 5 on 6 of 100 timed `wide` updates, 3 of 100 `wgrad` updates and none of the 50 BF16 control updates. Peak timed norms were 7.472, 7.315 and 4.903 respectively. The largest interim `wide` spike (18.316) was in warmup. These short synthetic comparisons cannot establish equal convergence or time to a target loss on real data.

## Which precision runs where

`SPARK_FP8` here applies only to the synthetic benchmark. The `fit500` training binary requires an explicit `--fp8` argument, with the same mode names. Omitting it leaves the original mixed precision default. Only 2K grouped fragments use the update-scoped cache.

| Mode | FFN projections | Eligible 1,280-input projections |
| --- | --- | --- |
| BF16 (unset) | BF16 | BF16 |
| `all` | E4M3 | BF16 |
| `wgrad` | E4M3 | E4M3 for dX and dW |
| `wide` | E4M3 | E4M3 for forward, dX and dW |

`wgrad` includes the input gradient as well as the weight gradient. The extension covers densely packed matrices with 1,280 or 2,560 output rows, including GDN QKV and output with weight reuse. It applies to matching mixed GEMMs with BF16 operands and FP32 output. Narrow results, unsupported strides and groups below 512 rows stay on their original path. The kernels compute dynamic tensor scales and accumulate in FP32 with cuBLASLt fast accumulation disabled. Recurrence, normalization, attention softmax, clipping and the optimizer do not use FP8. Validation disables FP8.

## What the profile changed

A local CUDA activity trace of the previous build at 2,560 rows showed 39,197 operations between two consecutive optimizer boundaries. About 1,900 of 2,192 ms were GPU activity, including about 408 ms of BF16 products, 389 ms of FP8 products and 269 ms in the two GDN backward chunk kernels. Gaps include host work, transfers and scheduling. The profiler hung on exit after printing results and was stopped. Only complete internal intervals informed the optimization. Its throughput is excluded from all comparisons.

- Stage the masked output gradient once per value tile in shared memory. Skip calculation of the state entering chunk zero because no gradient flows through the sequence boundary. Preserve the outgoing gradient. On SM 12.0, share the TF32 operand across four adjacent backward tiles and cap the register budget.
- Release post-SiLU QKV after preparing each GDN layer. Consume the post-SiLU output of the convolution already recomputed during backward. This also covers carried sequences, padded batches and configurations without convolution.
- Run the signed-square-root memory gate and its derivative on the GPU. Upload fixed fusion weights once per grouped update. Use one readback for all fusion parameter gradients and memory rows per fragment.
- Reuse attention and MLA packs within the optimizer update. Add latent norm gradients to the existing scale buffer when they fit. Keep the larger-rank fallback. Hold the 1,280-wide RMSNorm backward operands in registers and combine several rows before writing scale gradients.
- Prefer a workspace-free cuBLASLt plan for native FP8. If no such algorithm is available, search again with the original 16 MiB allowance. Keep that scratch allocation available. The heuristic runs once per shape, with the original FP32 accumulation settings.

### Matrix kernel selection

In a separate CUDA event probe I timed 14 row counts from 592 to 2,860 using constant E4M3 operands, FP32 outputs, a single stream and the same fast-accumulation setting. A warmup preceded three sets of six products per candidate. I summed the median ms/product over those shapes with equal weights. For the gate input gradient, all 14 default choices split the reduction over two or four partial products. For the down projection, 10 did. With a zero workspace preference the first supported choices did not split either product.

| Product | Default 16 MiB | Disable split reductions | Zero workspace preference |
| --- | ---: | ---: | ---: |
| Gate input gradient | 5.0270 | 3.4022 | 2.9845 |
| Down forward | 2.2193 | 1.7945 | 1.7069 |

These hot-buffer measurements only guide the search. Full FFN time in the step profile fell by 37.4 ms. This keeps algorithm choice with cuBLASLt and avoids hardcoded kernel IDs, startup tuning on live tensors or reduced accumulation precision.

### Matched step profile

CUDA events on update 3, 3,072 cap, two warmups and one profiled update. The earlier profile used `all`. The other profiles used `wide`, before and after the workspace preference change. These spans include nested operations and should not be added together. The wall time also includes host work. Profiles were collected at different times, so the table is useful for locating remaining costs. Use the same-session trials above for end-to-end comparisons.

| Stage, ms | [Earlier profile](GDN_5060TI.md) | Interim | New |
| --- | ---: | ---: | ---: |
| Whole update | 2355.9 | 1920.6 | 1885.5 |
| GDN forward and backward | 840.8 | 640.3 | 640.9 |
| GDN projections within that total | 241.3 | 159.8 | 160.8 |
| GDN chunk backward | 290.6 | 199.5 | 199.1 |
| State gradient within chunk backward | 109.2 | 67.5 | 67.3 |
| FFN | 670.0 | 612.8 | 575.4 |
| Attention | 246.8 | 203.8 | 204.6 |
| MLA | 206.9 | 161.5 | 162.0 |
| LM head | 64.2 | 57.6 | 57.6 |
| Lookup and memory gradient | 41.4 | 31.5 | 31.5 |
| Optimizers with synchronization | 54.0 | 48.9 | 48.1 |

### Exploratory runs

Two warmups and five measured updates, same global 16,384 positions/update. The 2,560 cap kept the intermediate builds within VRAM limits. These short screens include varying desktop activity and some low-priority builds. They are directional, particularly when two times are close.

| Implementation | Mode | Row cap | Inputs/s |
| --- | --- | ---: | ---: |
| Initial prototype, existing FFN setting | all | 2560 | 7436.8 |
| Same prototype, added backward products | wgrad | 2560 | 7622.3 |
| Same prototype, added both directions | wide | 2560 | 7651.6 |
| Shared upstream gradient | all | 2560 | 7609.3 |
| Plus four-tile backward | all | 2560 | 7710.7 |
| Plus memory fusion changes | all | 2560 | 7860.6 |
| Same build | wgrad | 2560 | 8014.0 |
| Same build | wide | 2560 | 8080.2 |
| Plus packed attention and RMSNorm | wide | 2560 | 8670.2 |
| Same build | wide | 3072 | 8773.4 |
| Plus QKV lifetime and latent gradients | wide | 3072 | 8737.9 |

The last change reduced the 3,072-row screen's CUDA pool peak from 13,888 to 13,568 MiB. It was retained for memory headroom.

## Verification and limits

- `verify_fp8` passed again after changing the workspace preference. It checks representable inputs, irregular row counts, cached layouts, accumulation and transposes, including both new projection sizes.
- All 20 focused CUDA tests passed, including dense and ragged GDN, mixed precision, recurrent carry, routed memory, MLA, MTP, the memory gate clamp, and the 1,280-wide RMSNorm residual and scale gradient.
- The Spark release suite passed 36 tests. With CUDA hardware enabled, all three multi-GPU tests passed separately on host, pipeline and BF16 transport, including uneven batches, restart and injected errors. The transport runs used a 5060 Ti and a 3060. These tests run without the experimental single-GPU FP8 mode. Private replay requires a dataset unavailable here.
- The existing FP32 `a_gated_delta_train_step_on_the_device_matches_the_host_or_skips_without_device` still fails after two Adam steps. Parameter `17[136]` was -0.20186129 GPU vs -0.2000069 CPU at tolerance 0.001. [Unmodified main](GDN_5060TI.md#numerical-checks) showed the same mismatch. No tolerance changed.
- In a separate synthetic `wide` save/reload test, the held-out loss at update 2 was 9.78843784 with an absolute reload delta of 0.00000000. It completed three further updates. The optimizer, model, memory table and cursor keep the original checkpoint formats. Production training remained off.
- Root and Spark formatting checks, root Clippy, CUDA all-target compilation and the four rate tests passed. CUDA sources compiled for both compute_86 and compute_120.

## Reproduce on an idle 16 GB RTX 5060 Ti

Use a fresh output directory and CUDA 13.1 on PATH. The GPU pool budget excludes other allocations, including the desktop. Watch actual free memory. For the previous binary repeat only the `all` trial in a separate checkout at `99dea03`. Run the same five trials at `5863a53` to repeat the interim trials. For the exploratory screens change to two warmups and five timed updates and set the indicated cap.

```powershell
$env:RAYON_NUM_THREADS = '6'
Remove-Item Env:SPARK_ADAM8_RMS,Env:SPARK_STEP_PROFILE,Env:SPARK_FP8_PROFILE,Env:SPARK_FP8 -ErrorAction SilentlyContinue
cargo build --manifest-path spark/Cargo.toml --release --features cuda --locked --bin bench_fit500 --bin verify_fp8
$bench = 'spark/target/release/bench_fit500.exe'
$gpu = @('--gpu','--gpu-device','0','--gpu-memory-budget-mib','12500')
$group = @('--group-rows','3072','--group-checkpoints','0','--reuse-weights')
$out = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $out
& spark/target/release/verify_fp8.exe
foreach ($trial in 'wide-1','bf16','all','wgrad','wide-2') {
    $env:SPARK_FP8 = $trial.Split('-')[0]
    if ($trial -eq 'bf16') { Remove-Item Env:SPARK_FP8 }
    & $bench @gpu @group --warmup 5 --steps 50 --output "$out/$trial.csv"
    if ($LASTEXITCODE) { throw "benchmark failed for $trial" }
}
$env:SPARK_FP8 = 'wide'
$env:SPARK_STEP_PROFILE = '3'
& $bench @gpu @group --warmup 2 --steps 1 --output "$out/profile.csv"
Remove-Item Env:SPARK_STEP_PROFILE
& $bench @gpu @group --warmup 2 --steps 3 --roundtrip-dir "$out/resume" --output "$out/reload.csv"
Remove-Item Env:SPARK_FP8
```

To repeat the CUDA checks and hardware tests, run the following separately on an idle system with the 5060 Ti and 3060 visible.

```powershell
cargo test --locked --lib --features cuda,spark12 -- gpu_gated_delta:: gated_delta_mixed_precision_step a_checkpointed_hybrid_step a_routed_memory_step memory_gate_matches_host a_gated_delta_mla_attention_train_step the_rmsnorm_kernels wide_rmsnorm_ an_mla_train_step an_mtp_train_step a_routed_mla_step device_carried_ --test-threads=1
cargo test --locked --lib --features cuda,spark12 -- a_gated_delta_train_step_on --test-threads=1
$env:RAYON_NUM_THREADS = '2'
cargo test --locked --release --manifest-path spark/Cargo.toml --features cuda --lib --bins -- --test-threads=1
$env:SPARK_ADAM8_RMS = '1'
$env:SPARK_SMALL_BUCKETS = '1'
foreach ($wire in 'host','pipeline','bf16') {
    $env:RB_TEST_TRANSPORT = $wire
    cargo test --locked --release --manifest-path spark/Cargo.toml --features cuda --lib -- --ignored --test-threads=1
}
Remove-Item Env:SPARK_ADAM8_RMS,Env:SPARK_SMALL_BUCKETS,Env:RB_TEST_TRANSPORT
```
