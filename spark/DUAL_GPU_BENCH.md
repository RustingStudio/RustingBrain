# Spark gradient exchange on two CUDA devices

The synthetic comparison uses the [200M curriculum model](MULTI_GPU_RESULTS.md) and [500M MTP benchmark](SPARK500_BENCH.md). All runs use BF16 mixed compute and FP32 master weights. The 200M optimizer is AdamW with FP32 moments. The 500M model uses Adam8 with the revised second-moment map and MTP depth one. Keep the optimizer settings unchanged when resuming.

## Measured input positions per second

The strongest gain in this comparison came from **500M at 2048**. With 5+3 windows, BF16 transfer reached **6904 positions/s** versus 5565 on the faster single GPU. The two BF16 trials were 6903 and 6906. At **200M and 4096**, one window per device left the 3060 on the critical path. The pair remained slightly slower than the 5060 Ti.

The table holds the splits and memory settings fixed within each row. “Dual host” is the original FP32 reducer, “Dual FP32” is the full-precision pipeline, and “Dual BF16” is the compressed pipeline. The [additional tuning runs](#additional-tuning-runs) cover faster settings at 200M 2K and 500M 4K. All ratios use fresh controls.

| Model | Length | Split | 5060 Ti | 3060 | Dual host | Dual FP32 | Dual BF16 | BF16 vs host | BF16 vs 5060 Ti |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| 200M | 2K | 2+2 | 12107 | 7620 | 9569 | 9918 | 11688 | +22.1% | -3.5% |
| 200M | 4K | 1+1 | 11183 | 7092 | 9143 | 9475 | 11042 | +20.8% | -1.3% |
| 200M | 8K | 1+1 | 9274 | 5686 | 9294 | 9491 | 10195 | +9.7% | +9.9% |
| 500M | 2K | 5+3 | 5565 | 3121 | 5859 | 6083 | 6904 | +17.8% | +24.1% |
| 500M | 4K | 2+2 | 4420 | 2745 | 4314 | 4427 | 4844 | +12.3% | +9.6% |
| 500M | 8K | 1+1 | 4411 | 2661 | 4216 | 4397 | 4788 | +13.6% | +8.5% |

### Recommended settings for this machine

- **200M, 2K.** Prefer the 5060 Ti with microbatch 4 if more than 14 GiB is available to the allocator. With tighter VRAM, try 3+1 with microbatches 3/1 and BF16 transfers. The longer comparison below was close enough that a repeatable advantage over microbatch 4 is uncertain.
- **200M, 4K.** Use the 5060 Ti alone, microbatch 1. There are only two whole windows in the update. A 1+1 split leaves a compute gap of about 261 ms even before synchronization.
- **200M, 8K.** Use BF16 1+1 for the two-window test only. The regular one-window curriculum still needs one device.
- **500M.** Use BF16 transfer with microbatch 1, 5+3 at 2K, 3+1 at 4K and 1+1 at 8K. Checkpoint 0/10, 12/18 and 22/24 blocks respectively. At 4K, 24/24 is a lower-memory alternative.
- **Full-precision communication.** Choose `--transport pipeline` to avoid extra rounding on device gradients. It gives a smaller gain than BF16 on this hardware. Keep `host` for the established behavior and single-device runs.

### Workloads and timing

Windows 11, WDDM driver 621.47, CUDA driver API 13.5. GPU 0 is an RTX 5060 Ti (16 GB, Gen5 ×8) and GPU 1 an RTX 3060 (12 GB, Gen4 ×4). These are the observed link widths under load. CUDA reported no peer access in either direction. The comparison uses the same machine, driver and synthetic inputs for each transport. The baseline consists of both single-GPU controls and the original `host` reducer. The first baseline trial was built at `ea74a2d`. The repeat and all new transports in the main table were built at `3407a6a`. Only the new pipeline changed between builds. Earlier numbers from the linked reports had different desktop load and trial lengths.

| Model | Length | Inputs/update | LM targets | MTP targets | Windows 0+1 | Micro 0/1 | Checkpointed blocks 0/1 |
|---|---:|---:|---:|---:|:---:|:---:|:---:|
| 200M | 2048 | 8192 | 8188 | — | 2+2 | 2/2 | 0/0 |
| 200M | 4096 | 8192 | 8190 | — | 1+1 | 1/1 | 0/0 |
| 200M | 8192 | 16384 | 16382 | — | 1+1 | 1/1 | 8/10 |
| 500M | 2048 | 16384 | 16376 | 16368 | 5+3 | 1/1 | 0/10 |
| 500M | 4096 | 16384 | 16380 | 16376 | 2+2 | 1/1 | 24/24 |
| 500M | 8192 | 16384 | 16382 | 16380 | 1+1 | 1/1 | 22/24 |

One optimizer update processes the whole row on **every** configuration. Each single GPU uses its own microbatch and activation checkpoint settings from that row. The sequence lengths are compared separately. Each independent process starts at seed 2020 with two warmup updates. The timed portion has six updates per 200M trial and four per 500M trial. The controls ran in host, GPU 0, GPU 1 order in the first round and in reverse order in the second. The new BF16 path ran before FP32 in round one, and after it in round two. These are short local trials. Pooled throughput counts all timed input positions once and divides by total elapsed time. Startup and validation are excluded. The 500M timer includes CSV writes. The 200M timer stops before printing each row.

- Times are mean milliseconds per timed optimizer update. Wall includes data preparation, lookup, computation, communication, clipping and synchronized optimization. Opt includes the sparse update. Compute is local forward and backward on the active worker(s), in device order.
- Sync includes transfer. On the pipeline it starts when the last backward finishes and includes remaining sparse accumulation, host reduction and norm checks. Transfer measures the exposed interval to completion of both device exchanges plus the host tensor copies. On the original path timing starts after sparse accumulation and transfer sums the bucket pull and push waits. These are wall intervals. CUDA event durations are not summed. Overlapping columns cannot be added.
- Pool is the peak CUDA allocator reservation in MiB. SMI is the highest device-wide used MiB sampled every 500 ms over both processes, including initialization, driver, display and unrelated allocations. The samples can miss short spikes. Slashes separate GPUs in device order. Loss is the mean over timed steps, with language model loss first and MTP loss second where applicable.

### 200M

| Length | Run | Trials (t/s) | Pooled t/s | Wall | Compute | Transfer | Sync | Opt | Pool | SMI | Loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2K | 5060 Ti | 12255 / 11962 | 12107 | 676.6 | 625.2 | 0.0 | 11.9 | 25.7 | 8832 | 9760 | 9.77188 |
| 2K | 3060 | 7643 / 7596 | 7620 | 1075.1 | 1020.5 | 0.0 | 10.6 | 30.5 | 8864 | 9173 | 9.77184 |
| 2K | Dual host | 9600 / 9538 | 9569 | 856.1 | 313.5/509.0 | 247.0 | 305.0 | 31.2 | 8832/8832 | 9760/9141 | 9.77186 |
| 2K | Dual FP32 | 9917 / 9920 | 9918 | 825.9 | 329.1/590.1 | 177.3 | 200.2 | 31.0 | 8896/8896 | 9841/9205 | 9.77186 |
| 2K | Dual BF16 | 11638 / 11738 | 11688 | 700.9 | 321.0/571.7 | 70.3 | 93.7 | 31.0 | 8896/8896 | 9824/9205 | 9.77186 |
| 4K | 5060 Ti | 11354 / 11017 | 11183 | 732.5 | 682.3 | 0.0 | 10.2 | 26.2 | 8832 | 9760 | 9.77138 |
| 4K | 3060 | 7106 / 7078 | 7092 | 1155.2 | 1100.0 | 0.0 | 10.4 | 31.2 | 8864 | 9173 | 9.77133 |
| 4K | Dual host | 9165 / 9121 | 9143 | 896.0 | 341.3/549.4 | 246.8 | 304.3 | 31.4 | 8832/8832 | 9760/9141 | 9.77135 |
| 4K | Dual FP32 | 9487 / 9464 | 9475 | 864.5 | 361.6/630.3 | 177.2 | 197.8 | 31.9 | 8864/8896 | 9795/9205 | 9.77135 |
| 4K | Dual BF16 | 11021 / 11064 | 11042 | 741.9 | 351.8/613.3 | 70.6 | 92.7 | 31.3 | 8864/8896 | 9792/9205 | 9.77135 |
| 8K | 5060 Ti | 9418 / 9134 | 9274 | 1766.7 | 1690.8 | 0.0 | 10.2 | 34.4 | 10304 | 11229 | 9.77211 |
| 8K | 3060 | 5695 / 5676 | 5686 | 2881.7 | 2799.8 | 0.0 | 10.3 | 40.3 | 8576 | 8852 | 9.77209 |
| 8K | Dual host | 9313 / 9274 | 9294 | 1762.9 | 844.3/1393.6 | 246.7 | 305.4 | 39.5 | 10240/8512 | 11165/8789 | 9.77208 |
| 8K | Dual FP32 | 9484 / 9498 | 9491 | 1726.3 | 875.0/1466.1 | 177.8 | 210.8 | 40.7 | 10304/8544 | 11247/8853 | 9.77209 |
| 8K | Dual BF16 | 10200 / 10190 | 10195 | 1607.1 | 866.9/1452.2 | 70.7 | 105.8 | 40.4 | 10304/8608 | 11229/8917 | 9.77208 |

### 500M

| Length | Run | Trials (t/s) | Pooled t/s | Wall | Compute | Transfer | Sync | Opt | Pool | SMI | Loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2K | 5060 Ti | 5620 / 5511 | 5565 | 2944.1 | 2836.3 | 0.0 | 18.5 | 54.6 | 11872 | 12797 | 9.78188 / 9.78385 |
| 2K | 3060 | 3125 / 3116 | 3121 | 5250.3 | 5125.4 | 0.0 | 18.1 | 72.6 | 9984 | 10293 | 9.78186 / 9.78386 |
| 2K | Dual host | 5871 / 5847 | 5859 | 2796.4 | 1767.4/1916.1 | 644.1 | 783.7 | 71.5 | 11584/9664 | 12509/9973 | 9.78192 / 9.78388 |
| 2K | Dual FP32 | 6081 / 6085 | 6083 | 2693.4 | 1814.8/1945.8 | 624.3 | 665.7 | 70.9 | 11616/9760 | 12544/10069 | 9.78193 / 9.78389 |
| 2K | Dual BF16 | 6903 / 6906 | 6904 | 2372.9 | 1748.6/1965.7 | 285.2 | 326.9 | 69.9 | 11648/9728 | 12549/10037 | 9.78193 / 9.78387 |
| 4K | 5060 Ti | 4482 / 4359 | 4420 | 3707.1 | 3597.0 | 0.0 | 18.2 | 56.4 | 7520 | 8445 | 9.77994 / 9.78288 |
| 4K | 3060 | 2745 / 2744 | 2745 | 5969.7 | 5844.2 | 0.0 | 18.5 | 72.4 | 7520 | 7829 | 9.77996 / 9.78288 |
| 4K | Dual host | 4310 / 4318 | 4314 | 3797.7 | 1785.3/2914.3 | 644.5 | 784.0 | 71.6 | 7520/7520 | 8445/7829 | 9.77998 / 9.78289 |
| 4K | Dual FP32 | 4419 / 4435 | 4427 | 3700.8 | 1829.9/2990.7 | 584.0 | 626.9 | 72.3 | 7616/7584 | 8543/7893 | 9.77999 / 9.78289 |
| 4K | Dual BF16 | 4836 / 4853 | 4844 | 3382.3 | 1820.5/2991.4 | 264.3 | 308.3 | 72.7 | 7584/7584 | 8512/7893 | 9.77999 / 9.78288 |
| 8K | 5060 Ti | 4404 / 4419 | 4411 | 3714.0 | 3612.7 | 0.0 | 16.4 | 52.1 | 11136 | 12056 | 9.77886 / 9.78159 |
| 8K | 3060 | 2668 / 2654 | 2661 | 6156.7 | 6033.4 | 0.0 | 19.5 | 71.1 | 9760 | 10069 | 9.77878 / 9.78159 |
| 8K | Dual host | 4212 / 4219 | 4216 | 3886.3 | 1804.8/3005.3 | 643.6 | 785.2 | 70.4 | 11136/9760 | 12091/10069 | 9.77883 / 9.78161 |
| 8K | Dual FP32 | 4394 / 4400 | 4397 | 3726.4 | 1870.6/3017.6 | 584.3 | 625.4 | 71.9 | 11200/9824 | 12128/10133 | 9.77880 / 9.78160 |
| 8K | Dual BF16 | 4771 / 4805 | 4788 | 3422.0 | 1848.4/3030.1 | 264.0 | 307.7 | 72.5 | 11200/9824 | 12155/10133 | 9.77883 / 9.78160 |

## Additional tuning runs

The 2K trials below used the same warmups and update counts as the main table. All dual tuning runs used BF16 gradient communication. The adaptive runs started at 2+2 for 200M and 4+4 for 500M. Both repeats selected the same splits after warmup. The timed split was fixed for every measured update.

| Model | 2K setting | Timed split | Trials (t/s) | Pooled t/s | Wall | Compute | Transfer | Sync | Opt | Pool | SMI | Loss |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 200M | 5060 Ti, micro 3 | - | 12128 / 12163 | 12146 | 674.5 | 625.3 | 0.0 | 9.4 | 25.9 | 11488 | 12455 | 9.77189 |
| 200M | 3+1, micro 2/1 | 3+1 | 12614 / 12148 | 12377 | 661.9 | 501.7/301.0 | 93.5 | 125.4 | 31.5 | 8896/6240 | 9863/6549 | 9.77187 |
| 200M | 3+1, micro 3/1 | 3+1 | 12264 / 13389 | 12801 | 639.9 | 465.8/299.7 | 93.3 | 135.5 | 35.4 | 11552/6240 | 12453/6508 | 9.77187 |
| 200M | Adaptive, micro 2/2 | 3+1 | 12589 / 12578 | 12583 | 651.0 | 501.1/300.0 | 93.5 | 114.9 | 31.8 | 8896/8896 | 9863/9205 | 9.77184 |
| 500M | Adaptive, micro 1/1 | 5+3 | 6885 / 6909 | 6897 | 2375.6 | 1763.6/1958.9 | 292.1 | 335.0 | 71.7 | 11616/9792 | 12583/10101 | 9.78194 / 9.78386 |

With three windows on GPU 0, processing all three together avoids a second backward on that GPU. The first 3/1 trial included a 913 ms update. The remaining five were 615–622 ms. Both trials and the outlier are included above.

### Longer 200M comparison at 2048

The single 5060 Ti can process all four windows together if sufficient VRAM is free. I checked this against the 3+1 split in two longer trials, each with three warmups and 16 timed updates. The dual cases used microbatches 3/1. All three used the same seeds, steps, 8192 inputs per update and zero checkpointed blocks. The first version of the pipeline at `ea74a2d` stages three pages after the final stack. The final implementation at `3407a6a` stages up to eight, also receives ready packets and checks again before the prelude.

| 2K setting | Split | Trials (t/s) | Pooled t/s | Wall | Compute | Transfer | Sync | Opt | Pool | SMI | Loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5060 Ti, micro 4 | - | 13117 / 13108 | 13113 | 624.7 | 577.0 | 0.0 | 10.6 | 24.2 | 14176 | 15096 | 9.77319 |
| Dual BF16, initial overlap | 3+1 | 13168 / 12188 | 12659 | 647.1 | 469.7/289.0 | 121.7 | 143.8 | 30.4 | 11552/6208 | 12533/6517 | 9.77321 |
| Dual BF16, final overlap | 3+1 | 13408 / 13084 | 13244 | 618.5 | 469.2/300.1 | 93.4 | 116.0 | 30.2 | 11648/6208 | 12576/6517 | 9.77323 |

The final version cut exposed transfer time by 28 ms versus the first pipeline at 3+1. The 1.0% pooled lead over the single card is smaller than the variation between runs. On a 2+2 split the extra overlap moved time into backward. In a 2K probe, exposed transfer fell from 122 to 70 ms while compute on the 3060 rose from 520 to 574 ms. That is why the end-to-end rate matters more than a reduction in a single timing column.

### Larger microbatch and activation memory trade-offs

The first row measures all four 2K windows on GPU 0 together. On 500M the 4K rows test a 3+1 split and fewer checkpointed blocks, first with the same activation settings as in the main comparison and then with 12/18. These settings trade activation memory for less recomputation. Optimizer settings and the input stream stayed fixed.

| Model, length, setting | Run | Split | Trials (t/s) | Pooled t/s | Wall | Compute | Transfer | Sync | Opt | Pool | SMI | Loss |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 200M, 2K, micro 4 | 5060 Ti | - | 12662 / 12713 | 12688 | 645.7 | 595.9 | 0.0 | 9.3 | 26.2 | 14176 | 15111 | 9.77187 |
| 500M, 4K, 24/24 | BF16 | 3+1 | 5283 / 5340 | 5311 | 3084.7 | 2658.1/1480.4 | 306.6 | 348.6 | 70.8 | 7584/7552 | 8558/7861 | 9.78002 / 9.78288 |
| 500M, 4K, 12 | 5060 Ti | - | 5070 / 5062 | 5066 | 3233.9 | 3129.3 | 0.0 | 16.9 | 54.4 | 12160 | 13127 | 9.77996 / 9.78286 |
| 500M, 4K, 18 | 3060 | - | 2885 / 2875 | 2880 | 5689.7 | 5567.5 | 0.0 | 18.4 | 71.6 | 9472 | 9781 | 9.78005 / 9.78290 |
| 500M, 4K, 12/18 | BF16 | 3+1 | 5874 / 5790 | 5832 | 2809.4 | 2379.5/1417.6 | 306.9 | 350.4 | 71.7 | 12192/9472 | 13168/9781 | 9.78000 / 9.78291 |

Changing the 4K split from 2+2 to 3+1 raised the BF16 result from 4844 to 5311 positions/s at 24/24 blocks. Reducing recomputation raised it again to **5832 positions/s**, 15.1% ahead of the faster 5060 Ti control at 5066. This required an additional 4608 MiB in the GPU 0 pool compared with 3+1 at 24/24 blocks.

## Why two replicas can be slower

Before changing the code I profiled `a755998` with competing desktop activity. At 2K with a 2+2 split and microbatch one, `host` took 271 ms for copies and 387 ms for synchronization per update. The existing `SPARK_DUPLEX` option took 277 ms and 409 ms. At 500M, 2K and 3+5, host copies took 704 ms of 965 ms synchronization. These short probes identified the communication cost. All speed comparisons above use fresh runs with the other GPU workload closed.

Each device produces a dense gradient for every optimizer update. A 199,423,328-parameter model has 797.7 MB of FP32 gradients, and 519,405,640 parameters have 2,077.6 MB. The tied embedding counts once. Host-resident tensors account for a small part of each total. Increasing the sequence length at fixed total positions does not reduce this traffic.

The [historical 200M 2K run](MULTI_GPU_RESULTS.md#measurements) took 743 ms on GPU 0 and 889 ms on the pair. The pair spent 322 ms synchronizing, including 259 ms transferring gradients. Keeping the rest constant, it would need synchronization below 176 ms to win. Both directions of CUDA peer access were unavailable on this machine. The 3060 negotiated PCIe Gen4 ×4 under load. The [earlier pinned-copy measurements](MULTI_GPU_RESULTS.md#measurements) were about 6.5 GB/s in each direction. Serial transfers alone can account for roughly 244 ms per 200M step on that link. Simultaneous transfers and moving fewer bytes can reduce that cost.

## Transport choices

- `host` retains the original CPU reduction. Both workers finish backward before each worker downloads a bucket. The coordinator combines both gradients and uploads the result to both devices. This remains the default.
- `pipeline` sends FP32 device gradients directly between worker threads through portable pinned host pages. Each GPU receives the peer's gradient and computes the same rank-ordered weighted sum in FP32. CPU-resident tensors still use the host reducer.
- `bf16` uses that pipeline with two BF16 values per 32-bit word, padding an odd tail independently per tensor. Both the local and remote gradients are rounded to nearest even before FP32 scaling and addition. Nonfinite values remain nonfinite. This is a lossy communication option.
- The existing optional NCCL transport remains available to the 200M runner where supported. The Windows comparison uses no NCCL or peer transfers.

The [RustingBrain implementation](../src/multi_gpu/pipeline.rs) keeps up to eight reusable 32 MiB pinned pages per rank and two device buffers of up to 32 MiB each. Every update uses fresh channels. On the final microbatch of a routed model, buckets containing only completed blocks can download on a separate stream while the routed stack finishes. The actual forward schedule excludes any block that still has a pending contribution. The tied embedding, fusion gradients, host norms and router state stay out of this early transfer. The second opportunity comes just before backpropagating through the prelude. If the faster worker has published packets, the other worker can upload and reduce them as soon as its matching local gradients have been packed. It never waits here for the other worker to finish backward. CUDA events protect page reuse. An exchange failure disconnects the peer and makes the team unusable for checkpointing.

Local accumulation uses the final microbatch's prediction count as its unit. Both ranks exchange their factors relative to the global target count. The coordinator checks reduced norms, clips once, and advances both optimizers and the shared lookup state once. Parameter order and checkpoint formats are unchanged.

`--adaptive` is optional in the two synthetic benchmarks. It estimates time per whole window from each worker's measured compute time during warmup, chooses the integer split minimizing the slower worker's estimated time, and requires a predicted improvement over 5% before changing. The timed split stays fixed. Microbatch efficiency and other GPU activity can make that approximation imperfect. Use the measured split explicitly when resuming the curriculum.

## Reproduce

From the repository root with the [CUDA libraries](../INSTALL_CUDA.md) on the process path, check both ordinals and free memory first. Close other GPU-heavy workloads for comparable timings. The commands generate synthetic inputs and do not write model checkpoints.

This loop runs the complete matrix on the final code. It interleaves controls and new transports. Leave both GPUs idle before each invocation. Each device's memory budget covers persistent state only. The 8K curriculum has just one window, so the 200M 8K comparison adds a second deterministic window on **every** configuration using the benchmark-only `--positions 16384`. This does not change the curriculum's 8K behavior.

```powershell
cargo build --manifest-path spark/Cargo.toml --release --locked --features cuda --bin bench --bin spark500
$env:RAYON_NUM_THREADS = '6'
$env:SPARK_ADAM8_RMS = '1'
Remove-Item Env:SPARK_DUPLEX,Env:SPARK_SMALL_BUCKETS,Env:SPARK_FP8 -ErrorAction SilentlyContinue
$bin = './spark/target/release'
$out = Join-Path $env:TEMP ("spark-dual-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $out
foreach ($trial in 1,2) {
    $cases = @('host','bf16','0','1','pipeline')
    if ($trial -eq 2) { [array]::Reverse($cases) }
    foreach ($n in 2048,4096,8192) {
        $micro = if ($n -eq 2048) { 2 } else { 1 }
        $pos = if ($n -eq 8192) { 16384 } else { 8192 }
        $ck = if ($n -eq 8192) { @(8,10) } else { @(0,0) }
        $mem = if ($n -eq 8192) { @(10900,10500) } else { @(9400,10500) }
        foreach ($case in $cases) {
            $dual = $case -notin @('0','1')
            $ids = if ($dual) { '0,1' } else { $case }
            $blocks = if ($dual) { $ck -join ',' } else { $ck[[int]$case] }
            $budget = if ($dual) { $mem -join ',' } else { $mem[[int]$case] }
            $wire = if ($dual) { $case } else { 'host' }
            & "$bin/bench.exe" --length $n --positions $pos --devices $ids --micro $micro --blocks $blocks --budget $budget --transport $wire --warmup 2 --steps 6 | Tee-Object "$out/200-$n-$case-$trial.log"
            if ($LASTEXITCODE) { throw '200M trial failed' }
        }
        $ck = if ($n -eq 2048) { @(0,10) } elseif ($n -eq 4096) { @(24,24) } else { @(22,24) }
        $mem = if ($n -eq 2048) { @(12500,10500) } else { @(11500,10500) }
        $first = if ($n -eq 2048) { 5 } elseif ($n -eq 4096) { 2 } else { 1 }
        foreach ($case in $cases) {
            $dual = $case -notin @('0','1')
            $id = if ($dual) { 0 } else { [int]$case }
            $other = @()
            if ($dual) { $other = @('--second',1,'--first',$first,'--second-budget',$mem[1],'--second-blocks',$ck[1],'--transport',$case) }
            $stem = "$out/500-$n-$case-$trial"
            & "$bin/spark500.exe" --gpu --gpu-device $id --gpu-memory-budget-mib $mem[$id] --adam8 --checkpoint-blocks $ck[$id] --seq-len $n --positions 16384 --batch-size 1 --mtp-depth 1 --mixed-precision true --warmup 2 --steps 4 --output "$stem.csv" @other | Tee-Object "$stem.log"
            if ($LASTEXITCODE) { throw '500M trial failed' }
        }
    }
}
```

The logs and CSVs report compute on each worker, exposed transfer, synchronization and loss. For sampled total VRAM, run `nvidia-smi --query-gpu=index,memory.used,memory.free,pcie.link.gen.current,pcie.link.width.current --format=csv -lms 500` in a separate terminal during each process.

### Split and memory experiments

Use the same binaries and environment. Repeat each variant twice in a fresh process. For the initial-overlap measurement, build the benchmark from commit `ea74a2d` separately. The longer microbatch-4 control also used `ea74a2d`. The single-device code did not change.

```powershell
$bench = "$bin/bench.exe"
$two = @('--length',2048,'--devices','0,1','--transport','bf16','--blocks',0,'--budget','9400,10500')
$one = @('--length',2048,'--devices',0,'--blocks',0,'--budget',9400)
foreach ($trial in 1,2) {
    & $bench @two --split 2 --micro '2,2' --adaptive --warmup 2 --steps 6
    & $bench @two --split 3 --micro '2,1' --warmup 2 --steps 6
    & $bench @two --split 3 --micro '3,1' --warmup 2 --steps 6
    & $bench @one --micro 3 --warmup 2 --steps 6
    & $bench @one --micro 4 --warmup 2 --steps 6
    & $bench @two --split 3 --micro '3,1' --warmup 3 --steps 16
    & $bench @one --micro 4 --warmup 3 --steps 16
    $base = @('--gpu','--adam8','--batch-size',1,'--mtp-depth',1,'--positions',16384,'--mixed-precision','true','--warmup',2,'--steps',4)
    $pair = @('--gpu-device',0,'--second',1,'--second-budget',10500,'--transport','bf16')
    $four = @('--seq-len',4096,'--gpu-memory-budget-mib',11500)
    & "$bin/spark500.exe" @base @pair --seq-len 2048 --gpu-memory-budget-mib 12500 --checkpoint-blocks 0 --second-blocks 10 --first 4 --adaptive --output "$out/auto-$trial.csv"
    & "$bin/spark500.exe" @base @pair @four --checkpoint-blocks 24 --second-blocks 24 --first 3 --output "$out/split-$trial.csv"
    & "$bin/spark500.exe" @base @pair @four --checkpoint-blocks 12 --second-blocks 18 --first 3 --output "$out/fit-pair-$trial.csv"
    & "$bin/spark500.exe" @base @four --gpu-device 0 --checkpoint-blocks 12 --output "$out/fit-0-$trial.csv"
    & "$bin/spark500.exe" @base --seq-len 4096 --gpu-memory-budget-mib 10500 --gpu-device 1 --checkpoint-blocks 18 --output "$out/fit-1-$trial.csv"
}
```

## Correctness

The existing parity, failure and recovery suite passed separately on `host`, `pipeline` and `bf16`. These comparisons use the [compact model](src/parallel/tests.rs). The values are maxima over the 20 masked single-vs-dual updates at MTP depth one. The two replicas had identical weight and optimizer digests on all 20 updates with each transport. The maximum absolute weight difference over the three post-restore updates was 2.3842e-7 for each transport.

| Transport | LM loss | MTP loss | Relative gradient L2 | Weight | Lookup |
|---|---:|---:|---:|---:|---:|
| Original limits | 0.02 | 0.02 | 0.10 | 1e-4 | 1e-4 |
| host | 0.00022853 | 0.00017543 | 0.065322 | 3.085e-6 | 5.765e-6 |
| pipeline | 0.00022853 | 0.00017543 | 0.065322 | 3.085e-6 | 5.765e-6 |
| bf16 | 0.00022823 | 0.00019892 | 0.046057 | 2.064e-6 | 1.909e-6 |

All 60 main trials completed with finite losses and gradient norms. Across the six fixed-workload comparisons the mean LM loss differed from GPU 0 by at most 0.000074 and mean MTP loss by at most 0.000044.

The tests also cover unequal splits, variable-length windows, repeated rows, both device orders, forced overflow, worker failure and handoff after a single-worker step. A separate library test segments a tiny model into 257-word buckets and checks both devices' results bit for bit against the ordered CPU sum, including BF16 rounding. It forces one worker to consume an early packet before finishing the remaining buckets. These results establish agreement on the fixtures only. Loss on synthetic tokens does not measure model quality.

```powershell
cargo test --locked --lib --features cuda,spark12 multi_gpu:: -- --include-ignored --test-threads=1
cargo test --manifest-path spark/Cargo.toml --release --locked --features cuda --lib --bins -- --test-threads=1
$env:SPARK_ADAM8_RMS = '1'
$env:RAYON_NUM_THREADS = '2'
$env:SPARK_SMALL_BUCKETS = '1'
try {
    foreach ($transport in 'host','pipeline','bf16') {
        $env:RB_TEST_TRANSPORT = $transport
        cargo test --manifest-path spark/Cargo.toml --release --locked --features cuda --lib -- --ignored --nocapture --test-threads=1
        if ($LASTEXITCODE) { throw "Parity failed for $transport" }
    }
} finally {
    Remove-Item Env:RB_TEST_TRANSPORT,Env:SPARK_SMALL_BUCKETS -ErrorAction SilentlyContinue
}
```

A separate full-size 500M check used the same 5+3 split and `--audit`. Each transport ran one warmup and two additional updates, excluded from the timing tables. Up to 128 central weights per trainable tensor were compared on the two devices after each step. The maximum absolute difference was zero on all three steps for both transports. These checks sample the full model. The compact tests above compare complete replica digests.

```powershell
$env:RAYON_NUM_THREADS = '6'
foreach ($wire in 'bf16','pipeline') {
    & "$bin/spark500.exe" --gpu --gpu-device 0 --gpu-memory-budget-mib 12500 --checkpoint-blocks 0 --second 1 --second-budget 10500 --second-blocks 10 --first 5 --seq-len 2048 --positions 16384 --batch-size 1 --mtp-depth 1 --mixed-precision true --adam8 --warmup 1 --steps 2 --transport $wire --audit --output "$out/audit-$wire.csv"
}
```
