# Spark 500M training throughput on the RTX 5060 Ti

See the [matched 500M architecture comparison](LAYOUTS_5060TI.md) for the faster optional GQA12 and Hybrid12 models. Existing Spark checkpoints require the original layout used here.

The [follow-up GDN and FFN kernel comparison](KERNELS_5060TI.md) reached **10,254.7 inputs/s** before integration with main. The integrated branch averaged **10,065.2 inputs/s** across three later runs. See the same-session controls and unresolved CPU comparisons in that report.

**10,065.8 input tokens/s** across two independent 50-update trials (10,067.3 and 10,064.3). Counting only valid next-token predictions gives **10,042.2 targets/s**. This clears 10,000/s for synthetic grouped 2K training with the unchanged SparkV1.2 500M architecture, Adam8 and MTP off. It says nothing about the speed of 4K, 8K, MTP or production data.

For this fixture on an idle 16 GB RTX 5060 Ti use `SPARK_FP8=compact` with `--reuse-weights --group-rows 3072 --group-overhead 450 --group-checkpoints 0`. The real trainer uses the explicit `--fp8 compact` flag. Keep BF16 as the default. Start private evaluations with the [paused-checkpoint procedure](FIT500.md#experimental-fp8-on-a-single-rtx-5060-ti) and a smaller group cap. Peak whole-card usage in the compact trials was 14,153 MiB with the desktop idle. Oversize fragments, larger caches or another application can exceed that envelope.

At 16,384 inputs per update, the goal allows 1,638.4 ms. The two trials averaged 1,627.69 ms. Across all twenty five-update cycles in these runs, the slowest cycle delivered 10,014.3 inputs/s and the fastest 10,119.6. Only 61 of 100 individual updates cleared 10,000/s. The average has **10.7 ms of margin**. Keep the distinction between an average and a per-update guarantee.

The new configuration delivered **+12.1%** vs the earlier PR head in this session and **+41.4%** vs the new BF16 control with identical groups. [Earlier measurements](PROJECTION_5060TI.md) were collected in a different session.

### Timing and comparability

Each long run uses five warmups and 50 measured optimizer updates. Wall throughput divides 819,200 timed inputs by the sum of step durations. This includes data generation, sparse lookups, forward, backward, clipping, both optimizers and synchronization. Startup, evaluation and checkpoint I/O are separate. [Every step including warmup](throughput_fit500_steps.csv) records the loss, pre-clip gradient norm, routing threshold and group sizes.

The input sequences, valid next-token targets (817,280) and fragment count (1,920) match in every trial. The two grouping policies change padding and the number of GPU submissions. Compare the rows at the same launch cost for strictly matched shapes. `377a6fd` is the prior PR head. `4e34f9c` is the new training code. Runs use GPU 0 only, so inter-GPU communication time is zero. Pool memory is the CUDA allocator peak. Whole-card memory includes desktop usage at 500 ms intervals and can miss short peaks. A game interrupted one exploratory launch. I excluded it and restarted it on an idle card.

| Build, mode, cost | Trial | Inputs/s | Targets/s | Wall s | Pool / card MiB | Mean LM | Mean norm | Peak norm warm / timed | Validation LM at 55 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4e34f9c compact 450 | 1 | 10,067.3 | 10,043.7 | 81.373 | 13312 / 14153 | 9.513250 | 2.731 | 14.218 / 13.246 | 9.177123 |
| 377a6fd wide 145 | 1 | 8,975.5 | 8,954.5 | 91.271 | 13696 / 14537 | 9.510510 | 2.508 | 6.980 / 6.314 | 9.173845 |
| 4e34f9c compact 450 | 2 | 10,064.3 | 10,040.7 | 81.397 | 13312 / 14153 | 9.508620 | 2.361 | 4.998 / 5.213 | 9.166990 |
| 4e34f9c bf16 450 | 1 | 7,117.7 | 7,101.1 | 115.093 | 13216 / 14057 | 9.512963 | 2.531 | 6.580 / 6.192 | 9.177376 |
| 4e34f9c compact 145 | 1 | 9,912.6 | 9,889.4 | 82.642 | 12480 / 13321 | 9.508413 | 2.419 | 4.842 / 6.818 | 9.169061 |

### Numerical checks

Held-out scores use the same four synthetic windows with FP8 disabled. Update numbers include warmup. Lower is better.

| Build, mode, cost | Trial | Initial | 5 | 30 | 55 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4e34f9c compact 450 | 1 | 9.791136 | 9.778798 | 9.480706 | 9.177123 |
| 377a6fd wide 145 | 1 | 9.791136 | 9.778041 | 9.473221 | 9.173845 |
| 4e34f9c compact 450 | 2 | 9.791136 | 9.777966 | 9.473531 | 9.166990 |
| 4e34f9c bf16 450 | 1 | 9.791136 | 9.777743 | 9.473142 | 9.177376 |
| 4e34f9c compact 145 | 1 | 9.791136 | 9.777698 | 9.471915 | 9.169061 |

All logged loss and norm values were finite. All 250 timed norms exceeded the unchanged clipping threshold of 1. In the two compact runs at cost 450, three of 100 timed norms exceeded 5, with a timed peak of 13.246. BF16 at the same cost had one such update in 50 and a peak of 6.192. The mean compact held-out LM loss at update 55 was 9.172057. Its difference from BF16 (−0.005319) is smaller than the spread of the two compact runs (0.010133). These short runs establish throughput and detect large numerical failures. They cannot establish convergence equivalence, especially given the gradient spikes. Treat compact as experimental.

At the unchanged grouping cost of 145, compact improved from the previous wide baseline by 10.4% with the same 600 groups and 851,470 padded rows. Moving to cost 450 gave a further 1.5% and required 450 groups and 888,320 padded rows. The compact and BF16 runs at 450 have the same per-update group and row counts. Input and target counts are identical across all configurations.

## Which changes helped

All figures below use synthetic `bench_fit500` on GPU 0, an RTX 5060 Ti 16 GB, driver 621.47, CUDA 13.1 and six Rayon threads. Each process starts from the same seed. The workload is the unmodified SparkV1.2 500M grouped 2K fixture, MTP off, Adam8, weight reuse and no activation checkpoints. A 3,072 padded-row cap applies to groups. Neither grouping nor the compact representation changes the 16,384 input positions per optimizer update.

### Short screens

Two warmups precede five updates. These short runs include some low-priority builds and desktop clock variation. The intermediate `compact` measurements used experimental builds. The table shows the path to the final configuration. The fastest screen alone is an unreliable estimate of sustained throughput.

| Change, cumulative within the table | Group overhead | Inputs/s | Peak pool MiB | Held-out LM at 7 |
| --- | ---: | ---: | ---: | ---: |
| `377a6fd` wide, earlier PR head | 145 | 8,428.4 | 13536 | 9.766484 |
| `0e77346` direct GDN gradients, scale caching | 145 | 9,124.8 | 13568 | 9.766110 |
| `3cc94e2` compact FFN above 511 rows | 145 | 9,327.9 | 12384 | 9.766171 |
| Compact cutoff at 128 rows | 145 | 9,449.3 | 12416 | 9.766276 |
| Also compact attention QKV | 145 | 9,602.7 | 12416 | 9.767401 |
| Also new GDN kernels | 145 | 9,906.6 | 12416 | 9.767218 |
| Same model, new groups | 320 | 10,050.6 | 13312 | 9.766929 |
| Same model, new groups | 450 | 10,032.1 | 13312 | 9.767869 |
| Same model, new groups | 600 | 9,992.3 | 13312 | 9.766747 |

At launch costs of 145, 320, 450 and 600 equivalent padded rows the five-update fixture uses 60 / 48 / 45 / 44 groups and 85,147 / 87,671 / 88,832 / 89,352 padded rows. The planner minimizes padded rows plus cost per group. It leaves individual documents intact, including indivisible oversize fragments, and preserves their valid targets and gradient weights. Padding, order of accumulation, routing thresholds and rounding can change. Omit `--group-overhead` for the original 145. This knob only affects grouped execution. A higher number is not always faster.

### Matched step profile

CUDA events on update 3 after two warmups, all at the **same 145 cost** and 17,048 padded rows. The events add overhead. Rows overlap and the state gradient is inside the GDN chunk backward. Use unprofiled runs to measure wall throughput.

| Inclusive span in ms | Earlier wide | Direct gradients | Compact FFN | Also short groups and QKV | Final compact |
| --- | ---: | ---: | ---: | ---: | ---: |
| Update wall | 1958.1 | 1854.4 | 1817.1 | 1768.2 | 1716.6 |
| FFN | 598.1 | 567.2 | 527.8 | 502.4 | 502.2 |
| GDN | 665.0 | 618.5 | 618.6 | 619.1 | 572.2 |
| GDN prepare | 44.2 | 42.6 | 42.7 | 42.6 | 39.1 |
| GDN scan | 53.7 | 52.5 | 52.6 | 52.7 | 43.1 |
| GDN chunk backward | 205.6 | 199.5 | 199.2 | 199.3 | 188.7 |
| GDN state gradient | 69.1 | 67.3 | 67.3 | 67.5 | 62.3 |
| GDN gradient additions | 24.6 | 9.0 | 8.8 | 6.5 | 6.1 |
| Attention | 211.0 | 203.3 | 203.5 | 177.6 | 177.7 |
| MLA | 167.5 | 160.8 | 159.7 | 160.5 | 160.6 |
| Language head | 59.3 | 57.6 | 57.6 | 57.6 | 57.6 |

A separate fine profile of the earlier head spent 62.8 ms on tensor maxima and 70.6 ms packing operands. The new implementation clears extrema in pages on the same stream and restores an immutable cached weight scale during the activation scan. For paired products one upstream gradient supplies both layouts. The output and QKV projections can write each band's gradient directly using the parameter's own overwrite or accumulate flag. This also preserves the live GDN input gradient.

With `compact`, eligible gate/up results and the down projection input gradient go straight to BF16. The FFN does its nonlinear arithmetic in FP32. The 1,920-output attention projection uses 1,280 / 320 / 320 bands. The grouped FP8 cutoff is 128 in this mode and 512 in `wide`. Tensor scaling remains dynamic, fast accumulation stays disabled, and weight gradients, residuals, optimizer state formats and the recurrence retain their previous types. Compact storage rounds earlier and is opt-in. The default remains mixed BF16.

### GDN CUDA experiments

I measured eleven variants of the chunk kernels separately before combining changes. The times below sum median GPU event times over four (sequences × width) layouts, 1×2048, 8×227, 1×1718 and 9×93. Each kernel was warmed up, then timed in five sets of 16 launches in alternating order. Outputs, dQ, dK, dV and both gate gradients were compared to the original for these fixtures. This is a microbenchmark. Real workloads weight these shapes differently.

| Variant | Prepare | Scan | State gradient | Parallel backward | Sum, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 1.302 | 1.664 | 1.642 | 3.921 | 8.530 |
| Four-column-tile U/W prepare | 1.184 | 1.664 | 1.641 | 3.924 | 8.413 |
| 32 value columns with two MMA tiles | 1.303 | 1.416 | 1.555 | 3.921 | 8.195 |
| Warp reductions for gate and triangular terms | 1.301 | 1.664 | 1.642 | 3.758 | 8.364 |
| Save dD in global memory | 1.302 | 1.663 | 2.097 | 3.533 | 8.594 |
| 8 value columns | 1.300 | 1.835 | 2.279 | 3.921 | 9.335 |

Caching dD slowed the reverse scan enough to cancel its benefit and required extra memory. The final implementation combines wider warp tiles and reductions with the original recomputation. It also emits the projection's BF16 gate operand directly when the forward auxiliaries would be discarded.

The four-tap convolution backward reuses the SiLU derivative for input and weight gradients. On 2,048 rows by 2,560 channels, the initial four-row-per-warp version took 0.219 ms vs 0.379 ms in two separate kernels. This timing describes the prototype. The final version reduces stripe partials in fixed order with a widened final sum, avoiding nondeterministic inter-block additions. The indexed convolution retains its own sequence mapping.

## What the hardware figures mean

[NVIDIA's RTX 5060 Ti specification](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/) lists 4,608 CUDA cores, a 2.57 GHz boost clock, 448 GB/s of memory bandwidth and 759 AI TOPS. For the arithmetic model, I use **dense products and FP32 accumulation**. The marketing TOPS include a different format and sparsity assumption.

The [Blackwell architecture paper, appendix C, table 6, pp. 54–56](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf#page=54) provides a way to estimate format-specific peaks. Its RTX 5070 example has 48 SMs at 2,512 MHz, 128 CUDA cores per SM, and 123.5 / 61.7 / 30.9 dense TFLOP/s with FP8 / BF16 / TF32 inputs. Dividing by 48 and 2.512 GHz gives approximately 1,024 / 512 / 256 operations per SM clock. The second figure in each pair in NVIDIA's table uses sparsity.

Assume those per-SM rates also apply to this GeForce Blackwell with 36 SMs. At 2,570 MHz this gives 94.74 / 47.37 / 23.69 TFLOP/s. This extrapolation is conditional on the clock and the instruction mix. GPU Boost changes the operating clock. At 2,760 MHz, the median in both previous 50-step trials when utilization exceeded 90% and card usage exceeded 13,000 MiB, the corresponding values are 101.74 / 50.87 / 25.44 TFLOP/s. Idle clocks and maximum supported clocks would both misrepresent sustained training.

### Why the 94.74 figure is too low for some FP8 kernels

I tested the two FP8 forms in the [PTX instruction reference](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma) on this card. The [CUTLASS discussion](https://github.com/NVIDIA/cutlass/issues/3732) reports a similar distinction. The [register-only test](../scripts/spark_mma.py) executes dense m16n8k32 products with eight independent accumulator chains and verifies every thread's final sum. It uses no sparsity, FP16 accumulator or actual change to the input values. The scaled form uses UE8M0 unit multipliers on both operands.

| FP8 inputs, FP32 accumulator | Median ms | TFLOP/s |
| --- | ---: | ---: |
| Plain E4M3 | 1.483909 | 104.197 |
| Block-scaled E4M3, scales 1 | 0.744630 | 207.645 |

Each launch is `1152 blocks × 8 warps × 256 iterations × 8 products × 2 × 16 × 8 × 32 = 154,618,822,656` operations. I alternated the order and took the median of seven sets of 32 launches after one warmup set. An early probe with identical accumulator seeds was discarded because redundant computations could collapse into one chain. The published test gives each chain a different starting value.

The measured ratio of 1.993 supports a second scenario with 2,048 FP8 operations per SM clock, giving 189.48 TFLOP/s at 2,570 MHz and 203.49 TFLOP/s at 2,760 MHz. The calculator defaults to this optimistic rate. `--plain` uses 1,024 instead. This is a local extrapolation. It does not identify which instructions cuBLASLt chose for each projection.

### Library and memory measurements

The [standalone CUDA 13.1 probe](../scripts/spark_gemm.cpp) reports 36 SMs and 32 MiB L2. It times the first available zero-workspace cuBLASLt plan on an idle card. E4M3 uses unit tensor scales with fast accumulation disabled. Output and compute types use FP32, with fast TF32 for the TF32 scenario. These are square hot-buffer products. Data generation, conversion and training are excluded. Results are medians of five sets of twelve products following one warmup set.

| Dimension | E4M3 TFLOP/s | BF16 TFLOP/s | TF32 TFLOP/s |
| ---: | ---: | ---: | ---: |
| 4096 | 185.648 | 49.136 | 24.833 |
| 6144 | 196.265 | 49.578 | 25.399 |

The checked-in probe repeated the 6,144 measurements at 196.196 / 49.817 / 25.516 TFLOP/s. The table above gives the initial probe with the same products and timing loop. A 512 MiB device copy took 2.80373 and 2.80406 ms in the two directions (five sets of 16 copies after warmup). Counting a read and a write gives 382.97 and 382.92 GB/s. At the latter rate, one 1.6384 s step could move 627.4 GB with that copy pattern. This measures a streaming copy. Training has very different access patterns.

### Counting the work

The actual workload has 496,790,600 core parameters and a separate 300,004,992-value sparse lookup. It repeats four layers, routes rows, pads fragments, processes causal attention tiles and differentiates a recurrent mixer. [The architecture](src/spark500.rs) stays fixed. A blanket six FLOPs per parameter per input would miss these differences.

- `gemm_work` counts two FLOPs per multiply-add over each submitted M × N × K, including batched products and the actual padded K in the FP8 weight gradient. The compact BF16 destination changes output bytes. It retains FP32 accumulation. The BF16 scenario gives even the FP32-input fast BF16 calls the benefit of the BF16 peak.
- [GDN](../src/cuda_gated_delta.rs) splits each FP32 operand into leading and residual TF32 values, then evaluates three products. Count three m16n8k8 tensor operations per tile. The implementation uses one layer's actual grid for each visit and rounds edge tiles. A complete chunk per head takes 13 units in forward and 26 in parallel backward, where one unit is `3 × 2 × 64³` operations. The state gradient adds eight units after the first chunk. Tails have their own shapes and reconstruct QK.
- [Causal FlashAttention](../src/cuda_flash.rs) covers `B(B+1)/2` pairs of 64-row tiles for `B = ceil(width/64)` over each sequence and query head. Each pair uses two forward products and seven backward products. The separate dQ and dK/dV passes both reconstruct the scores and the probability gradients.
- The [profiler](../src/spark_fp8_profile.rs) groups like shapes. Only work described above enters this estimate. Elementwise kernels, scaling and conversion, reductions, convolution, launch delays, lookup, optimizer work and synchronization have zero cost in this optimistic calculation. The model assumes a single compute stream with these product families executing in sequence.

For work totals F in TFLOP and rates P in TFLOP/s, the idealized time is `F8/P8 + Fbf/Pbf + Ftf/Ptf`. Divide the input count by that time. This gives a **conditional upper bound on this implementation** with the stated rates. It cannot certify any particular sustained throughput. A different algorithm could change the work. Measured square-matrix rates supply a separate scenario because particular shapes may run faster or slower.

For each kernel the [roofline model](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html) takes the larger of the ideal compute and memory times. At 10,000/s, 448 GB/s gives an optimistic budget of 734.0 GB of **actual DRAM transfers** per 16,384-input update. Counting logical reads and writes at the GEMM interface cannot establish that traffic. L2 reuse, repeated tile loads, scratch, conversions and non-GEMM kernels change it. Adding logical bytes divided by bandwidth to the arithmetic time would also count potential overlap twice.

### FFN traffic

Per eligible row and FFN visit, compact storage saves two bytes per element for each of three accesses to 7,936 gate/up values and two accesses to 3,968 hidden gradients. This gives `2 × (3 × 7936 + 2 × 3968) = 63,488` logical bytes. With the original 512-row cutoff, at most 82,502 rows per five-update cycle and 28 visits yield 29.33 GB per update. Routed rows can lower that figure. At 448 GB/s a one-pass DRAM transfer of that size takes 65.5 ms. This is a scale estimate, without a claim about actual DRAM traffic or time saved. The compact intermediate rounds earlier, so the benchmark tracks gradient norms and held-out losses as well as rate.

### Upper bound for the measured recipe

The [five captured profiles](throughput_5060ti/) span one complete sequence of synthetic layouts, updates 2–6 at cost 450, each in a fresh process. Only the shape and work counters enter the arithmetic estimate. A low-priority test build was running during some of these profiles. Timings for throughput come exclusively from the uninstrumented trials above.

| Counted work | Mean TFLOP per update | Ideal ms at 2,570 MHz, optimistic FP8 |
| --- | ---: | ---: |
| E4M3 to FP32 | 37.985 | 200.470 |
| E4M3 to BF16 | 14.859 | 78.421 |
| BF16 products, including fast BF16 | 2.967 | 62.624 |
| Causal FlashAttention tiles | 3.428 | 72.377 |
| GDN prepare and scan, triple TF32 | 0.692 | 29.221 |
| GDN backward including state, triple TF32 | 1.743 | 73.592 |
| Total from unrounded counts | 61.675 | 516.704 |

The [calculator](../scripts/spark_limits.py) sums 308.373 TFLOP across the five updates, or about 3.764 GFLOP per input. The counts include 123.657 GB of logical GEMM operands per update. The training figures measure the whole wall time and the following scenarios cover only the arithmetic above.

| Assumptions | Time for counted work per update | Inputs/s |
| --- | ---: | ---: |
| Plain FP8 instruction, 2,570 MHz | 795.595 ms | 20,593 |
| Unit-scaled FP8 issue rate, 2,570 MHz | 516.704 ms | 31,709 |
| Unit-scaled FP8 issue rate, 2,760 MHz | 481.134 ms | 34,053 |
| Measured 6144² square GEMM rates used everywhere | 494.115 ms | 33,158 |
| Actual two-run pooled training | 1,627.69 ms | 10,066 |

**About 34k inputs/s is an optimistic compute ceiling at the observed median clock, conditional on the counted kernels.** The 33k square-GEMM scenario also ignores the cost of reaching those rates. Neither is a prediction for the trainer. The gap between 481 ms and 1,628 ms includes work outside the model and imperfect utilization within it. It cannot all be recovered by optimizing one kernel.

For example, [step 3](throughput_5060ti/step3.txt) contains 2.407 TFLOP of triple-TF32 GDN work. At 2,760 MHz the ideal arithmetic time is 94.6 ms. The three timed GDN sections (prepare, scan and chunk backward) took 263.3 ms together. The scan passes state between successive chunks, and splitting operands, reductions, masking, shared memory and synchronization consume time too. This profile also records 46.4 ms for the optimizers including synchronization. It does not isolate a separate synchronization-only time. These measurements do not establish a hard DRAM limit or a practical ceiling for future kernels.

## Verification and limits

- All 25 focused tests passed, including dense and partial GDN chunks, four-tap convolution across stripes and short sequences, mixed precision, recurrent carry, routed memory, MLA, MTP, both SwiGLU paths, the gate cast and profiler accounting. The CUDA source compiled for SM86 and SM120.
- The first four-tap prototype accumulated inter-block sums in scheduling order. A new 259-row test exposed an absolute difference of roughly 0.000011 compared with a serial FP32 host sum. The implementation now uses stripe partials and a fixed widened final sum. The new long fixtures check every weight gradient against an independent FP64 dot-product reference at absolute tolerance 0.00001 and compare to the serial FP32 host result with scale-aware tolerance. The existing small fixture retains its original absolute checks.
- `verify_fp8` saw zero maximum sampled error on the exactly representable inputs for the tested dense products, including 141-row tails. It checks cached weights, unequal bands, overwrite and accumulation, transposes, and BF16 destinations against rounded FP32 output. These fixtures verify layout, scaling and accumulation. They do not measure quantization error on arbitrary real data.
- A separate synthetic compact checkpoint test saved at step 2 and reloaded model weights, optimizer state, progress and lookup memory. The held-out BF16 loss was 9.78840852 on both sides (reported delta 0.00000000). Training continued to step 5 with loss 9.77788568. This verifies reload and continuation on the fixture. No private pack or production training was used.
- Both Rust formatting checks, root library Clippy with warnings denied, both CUDA all-target checks and eight Python tests passed.
- **Known failure on this host.** The separate FP32-only two-step Adam comparison `a_gated_delta_train_step_on_the_device_matches_the_host_or_skips_without_device` failed at parameter `17[136]` with -0.20186129 GPU vs -0.2000069 CPU at tolerance 0.001. The previous PR head reproduced the same mismatch as [unmodified main](GDN_5060TI.md#numerical-checks). A separate experiment using scalar FP32 dots for small GDN tiles still failed and was discarded. No existing tolerance was relaxed.
- The Spark release suite passed 37 tests. All three hardware parity and recovery tests passed separately on host, pipeline and BF16 transports with both GPUs, including uneven batches, restart and injected errors. The two-device checks use the normal training path. The private dataset replay was skipped because the original 4B pack was unavailable.

## Reproduce

Run from the repository root with only an idle RTX 5060 Ti as device 0, enough free VRAM and no other training processes. The synthetic data generator needs no private corpus. The actual optimizer and losses run. Use a fresh process for every trial. The 12,500 MiB model budget does not cap total card VRAM.

```powershell
cargo build --locked --release --manifest-path spark/Cargo.toml --features cuda --bin bench_fit500 --bin verify_fp8
$env:RAYON_NUM_THREADS = '6'
$bench = 'spark/target/release/bench_fit500.exe'
$out = Join-Path $env:TEMP ("spark-test-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $out
$gpu = @('--gpu','--gpu-device','0','--gpu-memory-budget-mib','12500')
$group = @('--group-rows','3072','--group-checkpoints','0','--reuse-weights','--group-overhead','450')
Remove-Item Env:SPARK_FP8,Env:SPARK_STEP_PROFILE,Env:SPARK_FP8_PROFILE,Env:SPARK_ADAM8_RMS -ErrorAction SilentlyContinue
& spark/target/release/verify_fp8.exe
foreach ($trial in 'compact-1','bf16','compact-2') {
    if ($trial -eq 'bf16') { Remove-Item Env:SPARK_FP8 -ErrorAction SilentlyContinue }
    else { $env:SPARK_FP8 = 'compact' }
    & $bench @gpu @group --warmup 5 --steps 50 --output "$out/$trial.csv"
    if ($LASTEXITCODE) { throw "benchmark failed for $trial" }
}
$env:SPARK_FP8 = 'compact'
& $bench @gpu @group --warmup 2 --steps 3 --roundtrip-dir "$out/reload" --output "$out/reload.csv"
foreach ($s in 2..6) {
    $env:SPARK_STEP_PROFILE = "$s"
    & $bench @gpu @group --warmup ($s-1) --steps 1 --output "$out/step$s.csv" 2>&1 |
        ForEach-Object { "$_" } | Set-Content -Encoding utf8 "$out/step$s.txt"
    if ($LASTEXITCODE) { throw "profiling failed on step $s" }
}
Remove-Item Env:SPARK_STEP_PROFILE,Env:SPARK_FP8
```

For the previous head, build `377a6fd` separately, use `SPARK_FP8=wide` and omit the final `--group-overhead 450` pair. That revision uses a fixed cost of 145. To compare the original grouping on the current revision, set the cost to 145. To capture whole-card telemetry separately use `nvidia-smi --query-gpu=timestamp,index,memory.used,clocks.sm,utilization.gpu,power.draw,temperature.gpu --format=csv -lms 500`. It includes desktop memory and may miss peaks.

The following arithmetic checks run on CPU with the recorded profiles. For freshly captured logs substitute `$out` for the profile directory.

```powershell
$logs = (Get-ChildItem spark/throughput_5060ti/step*.txt).FullName
python scripts/spark_limits.py @logs
python scripts/spark_limits.py @logs --plain
python scripts/spark_limits.py @logs --mhz 2760
python scripts/spark_limits.py @logs --rates 196.265 49.578 25.399
python -B -m unittest discover -s scripts -p 'test_spark_*.py'
```

Optional idle-GPU reference probes require CUDA 13.1 on Windows with the runtime, cuBLASLt and NVRTC DLLs on PATH. Use an x64 Visual Studio developer shell with CUDA include and library paths. Builds and runs outside the repository keep the working tree clean.

```powershell
python scripts/spark_mma.py
$src = (Resolve-Path scripts/spark_gemm.cpp).Path
Push-Location $out
cl /O2 /EHsc "/I$env:CUDA_PATH/include" "$src" /link "/LIBPATH:$env:CUDA_PATH/lib/x64" cudart.lib
.\spark_gemm.exe
Pop-Location
```

Run the [CUDA and two-device checks](PROJECTION_5060TI.md#reproduce-on-an-idle-16-gb-rtx-5060-ti) separately. Include `compact_swiglu` and `gemm_accounting_counts` as additional test filters in the first CUDA command.
