# Spark 500M on the RTX 5060 Ti: the 16,000 input/s target

**10,254.7 input tokens/s** (10,230.7 valid next-token predictions/s) on one RTX 5060 Ti 16 GB. The matched baseline reached **10,062.8 input tokens/s**. The kernel changes saved 30.46 ms per update (1.91% more throughput) and 192 MiB of allocator peak. The target remains out of reach in these trials.

These are synthetic grouped 2K updates with Adam8, MTP off, the existing 496,790,600-parameter SparkV1.2 core, the same routing policy and current-tensor FP8 scales. Both builds use the `compact` experiment and reuse immutable packed weights within an update. BF16 remains the default. The results apply to this fixture and machine.

## Repeated comparison

Each fresh process uses five warmups, then 50 timed optimizer updates. The execution order was optimized A, baseline A, baseline B, optimized B. Each measured run processed the same 819,200 input positions, 817,280 valid targets, 1,920 fragments, 450 grouped batches and 888,320 padded rows. The [per-update CSV](throughput_5060ti/kernels_steps.csv) includes warmups and the routing threshold. Benchmarks used GPU 0 on Windows, driver 621.47, CUDA 13.1 and six Rayon threads. Desktop load varies. No game was detected during the completed runs. Low-priority compilation overlapped parts of the first pair.

| Training code | Trial | Inputs/s | Timed s | Pool / sampled card peak MiB | Mean train LM | Held-out BF16 LM at 55 | Largest timed grad norm |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `728335d` | A | 10,062.9 | 81.408 | 13,312 / 14,158 | 9.509806 | 9.175629 | 5.285 |
| `728335d` | B | 10,062.7 | 81.410 | 13,312 / 14,158 | 9.514874 | 9.176923 | 10.887 |
| `40cf860` | A | 10,254.8 | 79.885 | 13,120 / 13,966 | 9.513969 | 9.175041 | 8.513 |
| `40cf860` | B | 10,254.6 | 79.886 | 13,120 / 13,966 | 9.511159 | 9.172782 | 7.216 |

Pooled rates divide the total measured input count by summed time. The average final BF16 evaluation was 9.173911 with the changes and 9.176276 on the baseline. All reported losses and gradient norms were finite. The new runs had 4 timed norms above 5 out of 100, compared with 6 on the baseline. Clipping still uses threshold 1. Short synthetic trajectories cannot establish equivalent convergence. These numbers include the optimizer. Profiled updates and evaluations are excluded.

## Where the time went

The short screens below used five warmups and ten timed updates with identical options. Desktop conditions were different from the sustained trials. Compare within each set. Intermediate builds were cumulative development snapshots.

| Change | Inputs/s |
| --- | ---: |
| `728335d` | 9,483.7 |
| Reverse state scan and RMSNorm reduction | 9,530.1 |
| Also fused SwiGLU scale reductions | 9,567.5 |
| Also GDN tails and convolution replay | 9,663.0 |

CUDA event profiles of update 3 after two warmups are [available before](throughput_5060ti/before_kernels.txt) and [after](throughput_5060ti/after_kernels.txt). A separate [section profile](throughput_5060ti/sections.txt) from `0a725b9` adds per-section work counters and labels the cached tail algorithm. The training kernels are identical to `40cf860`. The table uses the earlier instrumentation on both sides. Timers are inclusive. In particular, the state scan is part of the chunk backward and both are inside GDN backward.

| Span in ms | Baseline | Optimized |
| --- | ---: | ---: |
| Update wall | 1,797.83 | 1,754.56 |
| GDN forward | 173.97 | 169.45 |
| GDN backward | 422.39 | 392.21 |
| GDN chunk backward | 191.10 | 168.84 |
| GDN reverse state scan | 63.24 | 51.86 |
| FFN forward | 154.32 | 155.65 |
| FFN backward | 375.47 | 365.17 |

* **Reverse state.** After all warps finish reading the old state to form dD, each output owns one state element. Update that element in place. On SM120, stage scaled keys in shared memory with a padded stride. In an isolated 2,048-token scan the median fell from 0.750 to 0.591 ms in the final selection run. Moving all of dD or the right-hand side for dU into shared memory hurt the full chunk kernel. Those variants were dropped.
* **Ragged chunks.** Keep the four-column-tile warp mapping for SM120 tails, including sequences shorter than 64. Use the actual valid extent and reuse the saved lower triangle for decay gradients. This removes one QK reconstruction per partial chunk. The 8 × 227-token microbenchmark took 0.965 ms for chunk backward vs 1.053 ms before. Existing CPU parity cases include 35, 127, 128 and 129 positions and a completely masked tail.
* **Convolution.** The forward pass only needs activated columns. During ordinary replay, the Q/K activations were already saved, so write pre-SiLU values for convolution backward and a compact V matrix for the recurrence. Indexed and carried layouts retain their full replay. The new tests compare both outputs against the original full layout.
* **FFN.** Take the magnitude maximum while writing rounded BF16 SwiGLU activations and both derivative bands. Each saved hidden activation retains its own device peak until dW. The next pack still uses its current scale and the same rounding, with FP32 accumulation. The separate [fine-grained baseline](throughput_5060ti/before_fp8.txt) and [new trace](throughput_5060ti/after_fp8.txt) measure 67.81 and 40.26 ms for amax. For each eligible row and FFN visit, removing two scans of 3,968 BF16 hidden values and one of 7,936 BF16 derivatives avoids 31,744 logical bytes of reads. The ordinary GDN convolution saves 15,360 logical bytes of writes per row and visit (2,560 forward and 1,280 replay FP32 elements). Neither quantity counts physical DRAM transactions. A faster reduction alone overstates the net benefit because the producer now performs extra work. RMSNorm also retains its original addition tree while completing the small reductions inside one warp.

## What would have to change to reach 16,000

A 16,384-input update at 16,000/s has 1,024 ms available. The optimized average was 1,597.71 ms, so the remaining gap is 573.71 ms, or 35.91% of update time. Using the optimized event profile as a rough allocation, GDN and FFN together take 1,082.48 / 1,754.56 ms. Even halving both spans with everything else unchanged would give approximately 14,829 inputs/s. That estimate scales the profile fractions to the sustained average. It assumes no change in routing, overlap or launch overhead.

If the other sections stay at their scaled 612.0 ms, GDN and FFN must fall from 985.7 to 412.0 ms combined (2.39× faster). For scale, the new section trace on step 3 gives an optimistic 204.3 ms of FFN products and 128.0 ms of GDN products and recurrence at 2,760 MHz. The combined 332.3 ms floor assumes peak issue rates on every counted operation. It leaves about 79.7 ms for everything else in both sections, including packing, nonlinearities, state traffic, reductions, convolution and launch gaps. This comparison mixes one shape profile with a steady-state average, so it is an engineering estimate. A second scenario with both sections twice as fast and the rest 20% shorter would give about 16,677 inputs/s. Neither scenario was observed.

The [earlier 34k arithmetic scenario](THROUGHPUT_5060TI.md#upper-bound-for-the-measured-recipe) assumes peak rates for each type and assigns zero time to all other work. Real projections have finite shapes, FP32 gradient accumulation and layout conversions. GDN has a dependency between consecutive chunks of a sequence. Even on this single GPU, softmax, attention and MLA, normalization, loss, lookup and the optimizer share the same step budget. A physical ceiling for every possible implementation cannot be inferred from these trials.

The next experiments worth measuring are a tiled recurrence that keeps state in registers across chunks, producing the down-projection gradient layout directly from the forward pack, and reducing attention/MLA and residual-path memory traffic. Any change to FP8 scaling, to the three TF32 terms in the recurrence, or to the number of active blocks needs an independent quality comparison. Skipping layers or counting padding would invalidate this comparison.

## Checks

- All 26 focused CUDA and accounting tests passed. `verify_fp8` passed the sampled projection and gradient checks, including known peaks on the second accumulation. The checkpoint reload at step 2 gave a held-out BF16 loss delta of 0.00000000. Three further updates completed.
- The Spark release suite passed 37 tests. All three [hardware parity and recovery tests](PROJECTION_5060TI.md#reproduce-on-an-idle-16-gb-rtx-5060-ti) passed separately on host, pipeline and BF16 transports. These use the regular two-device path. The private data replay was skipped because the dataset was unavailable.
- Nine Python tests, both formatter checks, the default root library Clippy check with warnings denied and both CUDA all-target checks passed.
- **Known failure.** The separate FP32-only two-step Adam fixture `a_gated_delta_train_step_on_the_device_matches_the_host_or_skips_without_device` still reports parameter `17[136]` at −0.20186129 GPU vs −0.2000069 CPU (tolerance 0.001). The earlier build gave the identical mismatch. No tolerance was changed.

## Reproduce

Use the [CUDA setup and device checks](THROUGHPUT_5060TI.md#reproduce) and an idle 16 GB card. The following PowerShell builds the baseline and training changes in temporary worktrees, leaves the current checkout alone and keeps all benchmark output outside the repository. Check that GPU 0 is the RTX 5060 Ti and stop if a game starts.

```powershell
$out = Join-Path $env:TEMP ("spark-kernels-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $out | Out-Null
foreach ($rev in '728335d','40cf860') {
    $tree = Join-Path $out $rev
    git worktree add --detach $tree $rev
    if ($LASTEXITCODE) { throw "worktree $rev" }
    try {
        cargo build --locked --release --manifest-path "$tree/spark/Cargo.toml" --features cuda --bin bench_fit500
        if ($LASTEXITCODE) { throw "build $rev" }
        Copy-Item "$tree/spark/target/release/bench_fit500.exe" "$out/$rev.exe"
    } finally { git worktree remove $tree }
}
$env:RAYON_NUM_THREADS = '6'
$env:SPARK_FP8 = 'compact'
Remove-Item Env:SPARK_FP8_PROFILE,Env:SPARK_STEP_PROFILE -ErrorAction SilentlyContinue
$opts = @('--gpu','--gpu-device','0','--gpu-memory-budget-mib','12500',
          '--group-rows','3072','--group-checkpoints','0','--reuse-weights','--group-overhead','450')
foreach ($trial in '40cf860-A','728335d-A','728335d-B','40cf860-B') {
    $rev = $trial.Split('-')[0]
    & "$out/$rev.exe" @opts --warmup 5 --steps 50 --output "$out/$trial.csv"
    if ($LASTEXITCODE) { throw "trial $trial" }
}
cargo build --locked --release --manifest-path spark/Cargo.toml --features cuda --bin bench_fit500 --bin verify_fp8
$bench = (Resolve-Path spark/target/release/bench_fit500.exe).Path
$env:SPARK_STEP_PROFILE = '3'
& $bench @opts --warmup 2 --steps 1 --output "$out/step.csv" 2>&1 | Set-Content -Encoding utf8 "$out/step.txt"
Remove-Item Env:SPARK_STEP_PROFILE
$env:SPARK_FP8_PROFILE = '3'
& $bench @opts --warmup 2 --steps 1 --output "$out/fp8.csv" 2>&1 | Set-Content -Encoding utf8 "$out/fp8.txt"
Remove-Item Env:SPARK_FP8_PROFILE
& $bench @opts --warmup 2 --steps 3 --roundtrip-dir "$out/reload" --output "$out/reload.csv"
& ./spark/target/release/verify_fp8.exe
python -B scripts/spark_limits.py spark/throughput_5060ti/sections.txt --sections --mhz 2760
python -B -m unittest discover -s scripts -p 'test_spark_*.py'
```
