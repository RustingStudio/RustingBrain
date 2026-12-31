# Spark 500M architecture experiments on one RTX 5060 Ti

**GQA12 averaged 16,604.8 input positions/s and 16,565.9 valid targets/s** over two independent 50-update trials with compact FP8. This required a new architecture. The original SparkV1.2 reached 10,176.1 inputs/s in its final 50-update control. An original Spark checkpoint cannot be continued as GQA12. Use `--layout spark` (the default) for existing runs.

These results apply to synthetic grouped 2K training with Adam8, MTP off and a 16 GB card. No corpus or production training slot was used. They do not establish training quality, convergence, long-context performance or dual-GPU scaling.

## Matched trials

GPU 0, Windows, NVIDIA driver 621.47, CUDA 13.1 and six Rayon threads. Each 50-update trial starts at seed 2020, warms up with five real updates, then times 50. Every 50-update run processes **819,200 inputs, 817,280 targets, 1,920 fragments, 450 groups and 888,320 padded rows**. Training uses eight 2,048-position windows per update with deterministic document boundaries. Each fragment contributes using the full target denominator. Clipping at 1, the optimizer and lookup update happen once per step.

Elapsed times include data generation, grouping, forward and backward, memory lookups, updates and final device synchronization. Evaluation, startup, checkpoint I/O and warmups are excluded. Communication between GPUs is zero. Final synchronization is included in wall time and was not isolated from optimizer work. Pool denotes peak CUDA reserved memory. The 12,500 MiB budget checks model placement and does not cap total runtime allocations. Card means whole-card usage sampled every 500 ms including the desktop, which may miss short peaks. No game was detected during completed trials. Some low-priority builds and tests ran concurrently with the first trials. Desktop clock and load can change between runs.

| Trial / layout | Precision | Inputs/s | Targets/s | Wall s | Pool / card MiB | Mean train LM | Peak pre-clip norm | Held-out BF16 LM at 55 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| square-A / GQA12 | Compact FP8 | 16,664.9 | 16,625.8 | 49.157 | 10,432 / 11,436 | 9.626744 | 2.370 | 9.061491 |
| square-B / GQA12 | Compact FP8 | 16,545.2 | 16,506.4 | 49.513 | 10,432 / 11,444 | 9.626670 | 2.370 | 9.061297 |
| hybrid-final / Hybrid12 | Compact FP8 | 15,547.9 | 15,511.5 | 52.689 | 11,072 / 12,079 | 9.619939 | 2.471 | 9.066866 |
| spark-final / Spark | Compact FP8 | 10,176.1 | 10,152.3 | 80.502 | 13,120 / 14,208 | 9.512414 | 15.446 | 9.173769 |
| B / GQA12 | Compact FP8 | 16,459.7 | 16,421.1 | 49.770 | 10,400 / 11,448 | 9.626828 | 2.374 | 9.061548 |
| Control / Spark | Compact FP8 | 10,091.2 | 10,067.5 | 81.180 | 13,120 / 14,214 | 9.510912 | 6.805 | 9.171766 |
| C / GQA12 | Compact FP8 | 16,374.1 | 16,335.7 | 50.030 | 10,400 / 11,423 | 9.626651 | 2.374 | 9.061341 |
| Hybrid12 | Compact FP8 | 15,131.4 | 15,095.9 | 54.139 | 11,040 / 12,085 | 9.620400 | 2.527 | 9.067294 |
| GQA12 | BF16 | 10,114.0 | 10,090.3 | 80.996 | 9,696 / 10,735 | 9.626017 | 2.376 | 9.060360 |

Trials square-A and square-B used the attention optimization at `3c32ae2`. They took 98.6702 seconds for 1,638,400 inputs. All 100 measured updates exceeded 14,000 inputs/s, 95 exceeded 16,000. Twenty non-overlapping five-update cycles ranged from 16,241 to 16,808 inputs/s. Both runs use the same GQA12 code as the final build. Subsequent code changes only affect GDN. The final Hybrid12 and Spark controls at `cf40494` include the revised GDN summation. The final Hybrid12 rate was 2.75% above the original Hybrid12 trial. It includes both the attention and GDN changes. The original Spark model moved from 10,091.2 to 10,176.1 inputs/s (+0.84%). This small difference is within normal desktop variability. Its pre-clip norm reached 15.45, so retain clipping and monitor the trajectory.

Rows B, Control, C, Hybrid12 and the BF16 run used `074c09f`, before pairing the output projection gradients. Trials B and C took 99.8001 seconds for 1,638,400 inputs. All 100 measured updates exceeded 14,000 inputs/s, 93 exceeded 16,000. Twenty non-overlapping five-update cycles ranged from 16,279 to 16,530 inputs/s. A separate earlier prototype run of GQA12 (pilot) reached 15,635.4 inputs/s and 15,598.7 targets/s with BF16 evaluation 9.061336. It predates the shared layout builder and GDN changes and is excluded from the two-run rate.

**Precision comparison.** On GQA12, the final compact FP8 path was 64.2% faster than the one BF16 run. Both started at BF16 validation loss 9.843935. After 55 updates, the mean compact evaluation was 9.061394, or 0.001034 higher than BF16. All losses and gradient norms were finite. Evaluation uses the same fixed four synthetic 2K sequences with FP8 disabled. This run covers only the beginning of the 1,000-update learning rate warmup. Comparisons across layouts also change the initialization and computation graph.

[Per-update CSV including warmups](throughput_5060ti/layout_steps.csv) · [Evaluation and VRAM records](throughput_5060ti/layout_eval.csv)

## Layout and grouping probes

The following short exploratory runs selected the architectures for longer tests. All use five measured updates after two warmups, compact FP8, 3,072 rows and overhead 450. Each includes 81,920 inputs and 81,728 valid targets. The first four used a prototype with the wider FFN kernels. The last used the updated GDN kernels. Treat changes between short runs as descriptive since desktop conditions also varied.

| Layout | Blocks × width | FFN | Active core | Inputs/s | Pool MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| GQA10 | 10 × 2,560 | 3,840 | 502,080,000 | 15,098.7 | 10,240 |
| GQA16 | 16 × 1,536 | 5,120 | 497,874,432 | 15,123.2 | 10,592 |
| GQA12 | 12 × 2,048 | 4,608 | 500,238,336 | 15,516.3 | 10,400 |
| Hybrid12 before GDN changes | 12 × 2,048 | 4,608 | 504,858,944 | 13,378.2 | 11,040 |
| Hybrid12 after GDN changes | 12 × 2,048 | 4,608 | 504,858,944 | 15,200.0 | 11,040 |

The following runs used 4,096 rows and ten measured updates after five warmups. The input and target counts were identical. Grouping changes padding and can change floating-point results.

| Layout | Overhead | Groups | Padded rows | Inputs/s | Pool MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| GQA12 | 230 | 94 | 173,392 | 16,408.9 | 10,624 |
| GQA12 | 450 | 76 | 179,914 | 16,542.6 | 10,752 |
| GQA12 | 800 | 70 | 183,144 | 16,403.4 | 10,752 |
| Hybrid12 | 450 | 76 | 179,914 | 15,198.4 | 11,744 |

These grouping probes used `074c09f`. Keep the 3,072/450 grouping for this benchmark. Raising the cap saved launches at overhead 450, but the short-run gain over the longer trials was under 1% and cost 352 MiB of pool memory. Increasing the overhead to 800 saved six more groups at the expense of 3,230 extra padded rows.

## Using the results

For a fresh throughput experiment on the same GPU, select `--layout gqa12`, compact FP8, 3,072 grouped rows, overhead 450, no block checkpointing and weight reuse. Use `--layout hybrid12` to retain two GDN layers. An existing SparkV1.2 run must keep `--layout spark`. Keep BF16 as the default until longer training validates the loss trade-off. The benchmark flags below do not change trainer defaults.

To recompute the pooled GQA12 result from the checked-in records, divide total positions and targets by total seconds after removing warmups.

```powershell
$timed = Import-Csv spark/throughput_5060ti/layout_steps.csv | Where-Object {
    $_.trial -in 'square-A','square-B' -and $_.warmup -eq 'false'
}
$seconds = ($timed | Measure-Object -Property seconds -Sum).Sum
($timed | Measure-Object -Property positions -Sum).Sum / $seconds
($timed | Measure-Object -Property targets -Sum).Sum / $seconds
```

## Where the time went

[Original Spark trace](throughput_5060ti/layout_spark.txt), [GQA12 trace](throughput_5060ti/layout_gqa12.txt) and [Hybrid12 trace](throughput_5060ti/layout_hybrid12.txt) at step 3 of separate processes using `074c09f`, after two warmups. Each used the same 10 groups and 17,492 padded rows. Times are milliseconds. Sections nest, so the rows cannot be added.

| Operation | Spark | GQA12 | Hybrid12 |
| --- | ---: | ---: | ---: |
| GDN forward + backward | 156.62 + 368.80 | absent | 40.23 + 94.26 |
| MLA forward + backward | 46.21 + 116.21 | absent | absent |
| Attention forward + backward | 40.20 + 139.35 | 81.58 + 278.75 | 68.18 + 228.34 |
| FFN forward + backward | 153.30 + 364.62 | 113.59 + 252.78 | 111.74 + 249.54 |
| LM head | 59.33 | 94.43 | 92.70 |
| Fragments, wall | 1,600.67 | 949.53 | 1,014.91 |
| Lookup handling, wall | 35.58 | 35.72 | 33.66 |
| Optimizer and final sync, wall | 47.36 | 42.21 | 42.78 |
| Whole update, wall | 1,686.17 | 1,029.50 | 1,093.65 |

The original has 24 blocks and schedules four a second time with routing. The trace has 280 FFN calls per direction across ten groups. GQA12 uses 120. It spends more time on attention and the vocabulary head. The shorter schedule, fewer FFN calls and removal of the GDN recurrence and MLA more than offset that cost at 2K. Attention backward and FFN backward still account for about half of the GQA12 step. Longer sequences can shift this balance because the attention work grows quadratically.

The GQA12 trace showed 120 BF16 projection products outside the FFN. In the revised wide-attention backward pass, the square output projection reuses the same quantized upstream gradient for the input and weight gradients. It writes the input gradient directly into the BF16 activation read by FlashAttention. Across 55 updates, the number of paired backward calls rose from 17,820 to 23,760. Compared with B and C the pooled improvement was 1.15%, with 32 MiB more pool memory. A 20-update control between square-A and square-B on `074c09f` reached 16,258.9 inputs/s. The observed difference is small enough that desktop variability matters.

For Spark and GQA12 respectively, the [arithmetic model](../scripts/spark_limits.py) counts 61.15 and 53.76 TFLOP and 118.36 and 78.67 GB of logical GEMM operands per profiled update. Logical bytes count tensor references and do not measure DRAM traffic. With the [same optimistic peak-rate assumptions](THROUGHPUT_5060TI.md) at 2,760 MHz, the modeled arithmetic takes 477.55 vs 360.37 ms. At 16,000 inputs/s the total budget is 1,024 ms. The model omits memory stalls, kernel dispatch, reductions, optimizer work and all host overhead. A single profiled sample can be slower than the unprofiled mean.

## What changed

* The new layouts preserve a 16,384-token tied vocabulary, two n-gram fusions, 300,004,992 lookup values, 64-dimensional attention heads and a 4:1 query/KV ratio. All core parameters count as active. The new layouts use full causal grouped-query attention, omit MoR, layer repeats and MLA, and have an empty threshold field. `hybrid12` replaces blocks 2 and 8 (zero based) with 16-head GDN. Its GDN still uses 64 key and 128 value channels per head.
* For the cached mixed-precision GDN path, gate-down, write and decay share a 64-column projection. CUDA kernels split the forward result and join the backward derivatives. FP32 weight gradients accumulate into the original three buffers. Padding is zero for ten heads. The SM120 saved-dD backward path now handles 16 heads too. The recurrence stays FP32 with the existing three-term TF32 products.
* The compact SwiGLU kernels use the actual FFN width when indexing four-element vectors and collecting the peak from rounded BF16 values. The supported FP8 projection shapes now include the new models. The optimizer still receives FP32 gradients. FP8 E4M3 is opt-in. The default remains BF16 mixed precision.

## Correctness checks and limits

* `verify_fp8` passed all 93 forward, input-gradient and weight-gradient cases. Maximum sampled error was zero against the exactly quantized reference. Fused overwrite and accumulation passed. This checks execution given quantized operands. Quantization itself changes the gradients relative to BF16.
* Both reload checks saved the weights, lookup table, optimizer state and progress after step 2. At `074c09f` the BF16 evaluation was 9.84314275 before and after reload. On the final build evaluation loss was 9.84311080 immediately before and after reload. Three more updates completed. At step 5, BF16 evaluation was 9.83949304 vs 9.83947110 in the uninterrupted run. The step-4 pre-clip norm was 1.76812 vs 1.75997. Checkpoints store FP32 moments which are quantized on return to Adam8. These checks cover loading and continuing. They do not establish bitwise continuation. The private corpus and Linux slot rotation were outside this test.
* The 5060 Ti passed 35 focused CUDA checks, including the 10/16-head control bands, repeated gradient accumulation, the 16-head masked backward case and all four SwiGLU widths. The RTX 3060 passed 15 of 15 GDN checks. All three parallel tests (parity, resume, two CUDA devices) passed for each of the host, pipeline and BF16 transports.
* **Fixed long GDN gradients.** At `074c09f`, the [aggregate comparison](KERNELS_5060TI.md#checks-on-the-integrated-code) across two 769-token sequences exceeded the scaled tolerance of 0.0002. The normalized QKV weight-gradient error at element 8220 was about 0.000232 on the 5060 Ti and 0.000311 on the 3060. The new 16-head length-129 case also had error 0.0002091 on the 3060. A scalar FP32 recurrence passed these comparisons. The final implementation keeps the three TF32 tensor products and accumulates the two cross terms separately from the main dot product until the end of each reduction. Both aggregate tests now pass on both GPUs, as do the direct per-row recurrence checks with FP32 and mixed precision.
* **One separate FP32 Adam test still fails.** The two-step test `a_gated_delta_train_step_on_the_device_matches_the_host_or_skips_without_device` compared parameter `17[136]` at −0.20186529 on GPU vs −0.2000069 on CPU (tolerance 0.001). The earlier kernel gave −0.20186129 and the scalar FP32 diagnostic gave −0.20188709. A diagnostic run read back the Adam moments after each step. The first FFN down projection (16 × 32) started at −0.19877875 for this element. After the first update the CPU and GPU first moments were −1.64007e−9 and −7.71192e−10. With β₁ = 0.9 those imply effective gradients of −1.64007e−8 and −7.71192e−9. Both are close to Adam's ε = 1e−8. The first bias-corrected update has magnitude `0.01 × |g| / (|g| + ε)`, giving 0.00621222 and 0.00435408. That accounts for 0.00185813 of the final 0.00185838 discrepancy. This identifies the amplification mechanism. The upstream source of the approximately 8.69e−9 gradient difference remains unresolved. Changing ε would change the optimizer. The test remains enabled.
* The Spark release suite passed 38 tests, with four ignored by default. Eleven Python checks passed, including profile shape validation. No tolerance changed.

## Reproduce

From the repository root in PowerShell with [CUDA configured](THROUGHPUT_5060TI.md), use a free 16 GB RTX 5060 Ti on device 0 and a new output directory. Stop other GPU jobs and run one command at a time. This invokes only the synthetic benchmark. For the original profiles and layout comparison, run the same commands from a checkout of `074c09f`. To repeat the GQA12 runs, use `3c32ae2` or this branch. The real trainer accepts `--fp8 compact` explicitly and ignores the benchmark's environment variable.

```powershell
cargo build --locked --release --manifest-path spark/Cargo.toml --features cuda --bin bench_fit500 --bin verify_fp8
if ($LASTEXITCODE) { throw 'build failed' }
$out = Join-Path $env:TEMP ('spark-layout-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $out | Out-Null
$bench = (Resolve-Path spark/target/release/bench_fit500.exe).Path
$env:RAYON_NUM_THREADS = '6'
Remove-Item Env:SPARK_FP8_PROFILE,Env:SPARK_STEP_PROFILE,Env:SPARK_ADAM8_RMS -ErrorAction SilentlyContinue
$base = @('--gpu','--gpu-device','0','--gpu-memory-budget-mib','12500',
          '--group-checkpoints','0','--reuse-weights')
$opts = $base + @('--group-rows','3072','--group-overhead','450')
$env:SPARK_FP8 = 'compact'
foreach ($name in 'gqa12-B','spark-control','gqa12-C','hybrid12-full') {
    $layout = $name.Split('-')[0]
    & $bench @opts --layout $layout --warmup 5 --steps 50 --output "$out/$name.csv"
    if ($LASTEXITCODE) { throw "benchmark failed $name" }
}
Remove-Item Env:SPARK_FP8
& $bench @opts --layout gqa12 --warmup 5 --steps 50 --output "$out/bf16.csv"
$env:SPARK_FP8 = 'compact'
& $bench @opts --layout gqa12 --warmup 2 --steps 3 --roundtrip-dir "$out/reload" --output "$out/reload.csv"
foreach ($layout in 'gqa10','gqa16','gqa12','hybrid12') {
    & $bench @opts --layout $layout --warmup 2 --steps 5 --output "$out/screen-$layout.csv"
}
foreach ($cost in 230,450,800) {
    & $bench @base --layout gqa12 --group-rows 4096 --group-overhead $cost --warmup 5 --steps 10 --output "$out/groups-$cost.csv"
}
& $bench @base --layout hybrid12 --group-rows 4096 --group-overhead 450 --warmup 5 --steps 10 --output "$out/hybrid-groups.csv"
$env:SPARK_STEP_PROFILE = '3'
foreach ($layout in 'spark','gqa12','hybrid12') {
    & $bench @opts --layout $layout --warmup 2 --steps 1 --output "$out/step-$layout.csv" 2>&1 | Set-Content -Encoding utf8 "$out/step-$layout.txt"
    python -B scripts/spark_limits.py "$out/step-$layout.txt" --sections --mhz 2760 --target 16000
}
Remove-Item Env:SPARK_STEP_PROFILE,Env:SPARK_FP8
& ./spark/target/release/verify_fp8.exe
cargo test --locked --release --manifest-path spark/Cargo.toml --features cuda --lib --bins -- --test-threads=1
python -B -m unittest discover -s scripts -p 'test_spark_*.py'
cargo test --locked --lib --features cuda,spark12 -- gpu_gated_delta:: --test-threads=1
cargo test --locked --lib --features cuda,spark12 -- a_gated_delta_train_step_on --test-threads=1
```

For the additional dual-device checks use both idle cards with their normal ordinals. These checks cover the existing parallel engine on test fixtures and do not measure scaling of the new architectures.

```powershell
$env:RAYON_NUM_THREADS = '2'
$env:SPARK_ADAM8_RMS = '1'
$env:SPARK_SMALL_BUCKETS = '1'
foreach ($transport in 'host','pipeline','bf16') {
    $env:RB_TEST_TRANSPORT = $transport
    cargo test --locked --release --manifest-path spark/Cargo.toml --features cuda --lib -- --ignored --nocapture --test-threads=1
}
Remove-Item Env:RB_TEST_TRANSPORT,Env:SPARK_SMALL_BUCKETS,Env:SPARK_ADAM8_RMS
```
