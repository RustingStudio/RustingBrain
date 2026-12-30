# SparkV1.2 500M CUDA benchmarks

The [two-GPU benchmark report](DUAL_GPU_BENCH.md) compares both single GPUs with the original host reducer and the new FP32 and BF16 transports at 2048, 4096 and 8192. It includes timings, memory, losses, parity results and the exact device settings.

The `spark500` binary runs synthetic, synchronized optimizer updates with one model on one or two GPUs. It does not write a model. The [fit500 trainer](FIT500.md) still owns the original single-device pack format and the [200M curriculum](MULTI_GPU_RESULTS.md) uses its own schedule. All three use the local library.

The 500M benchmark uses the same [model definition](src/spark500.rs) as fit500. The default adds a shared prediction head of 22,615,040 weights to the 496,790,600-weight trunk. MTP depth 1 predicts t+2 and has weight 0.1. Depth 2 reuses the same head for t+3. Depth 0 initializes and then drops the head to preserve the trunk's seeded initialization. All configurations have 300,004,992 additional host lookup values.

## Reproduce a comparison

Use the [CUDA setup](../INSTALL_CUDA.md) with CUDA 13 NVRTC, cuBLAS and cuBLASLt. These examples assume a 16 GB SM 12.0 card at CUDA ordinal 0 and a 12 GB card at ordinal 1. Check free memory first. The placement budget estimates persistent state. Leave room for activations, staging and other processes. Use a fresh output filename for each invocation.

```powershell
cargo build --manifest-path spark/Cargo.toml --release --locked --features cuda --bins
$env:RAYON_NUM_THREADS = '6'
$env:SPARK_ADAM8_RMS = '1'
$bench = './spark/target/release/spark500.exe'
$common = @('--gpu','--adam8','--batch-size','1','--seq-len','2048','--positions','16384','--mtp-depth','1','--warmup','2','--steps','6')
& $bench @common --gpu-device 0 --gpu-memory-budget-mib 12500 --checkpoint-blocks 0 --output single.csv
& $bench @common --gpu-device 1 --gpu-memory-budget-mib 10300 --checkpoint-blocks 10 --output second.csv
& $bench @common --gpu-device 0 --gpu-memory-budget-mib 12500 --checkpoint-blocks 0 --second 1 --second-budget 10300 --second-blocks 10 --first 5 --output pair.csv
```

With eight complete windows, `--first 5` gives the first GPU five and the second three. The two workers accumulate local gradients before one bucketed FP32 reduction, one global clip decision and one update per replica. They read one snapshot of the host tables. Duplicate sparse gradients merge in window order before Adagrad commits. Routing quantiles replay in global window order after a finite update. Each horizon uses its own count of valid targets.

Change `--seq-len` and keep 16,384 positions per update for length comparisons. Start with 24 checkpointed blocks when memory is tight. At 4K use a 2+2 split and at 8K use 1+1. For longer 2K measurements use 10 warmups and 100 timed updates. The reported rate counts input positions once. Timing includes data generation, transfer, forward, backward, clipping, optimization, synchronization and sparse updates. Evaluation and startup are separate. The optional `--audit` saves gradient and weight samples and adds overhead. Synthetic losses check repeatability only.

## Experimental FP8 on GPU 0

```powershell
./spark/target/release/verify_fp8.exe
$env:SPARK_FP8 = 'all'
try {
    & $bench @common --gpu-device 0 --gpu-memory-budget-mib 12500 --checkpoint-blocks 0 --output fp8.csv
} finally {
    Remove-Item Env:SPARK_FP8 -ErrorAction SilentlyContinue
}
```

Only `spark500` and `pretrain --spark500` opt in through this variable. Supported modes are `all`, `gate`, `down` and `backward`. The shape checks target the 1,280 → 7,936 packed gate/up and 3,968 → 1,280 down projections. Aligned row counts from 1,024 to 8,192 in multiples of 32 use native E4M3 products on SM 12.0. Other shapes remain on the existing path. The FP8 experiment rejects paired execution. Use the printed native forward, input-gradient, weight-gradient and fused-pair counters to confirm dispatch. The first call compiles the kernels. Check the counters before interpreting a speed comparison.

The E4M3 kernels measure each operand's current maximum on device and round with finite saturation. cuBLASLt accumulates into FP32 with fast accumulation disabled. Backward packs the output gradient into both layouts once and writes each weight band directly to the parameter gradient with the correct accumulation factor. The optimizer still uses master FP32 weights. Gated DeltaNet keeps its recurrence in the original precision. Its 64-row preparation reuses spare space in the masked triangle to carry the inverse into backward.

On SM 12.0, the Gated DeltaNet scan, reverse scan and backward kernels specialize for 10 heads, 64 keys and 128 values per head and complete 64-row chunks. Both scans use 16-column tiles. Row masks still apply. Other shapes, partial chunks and other GPU architectures use the general kernels.

The optional Adam8 map squares unsigned second-moment codebook levels so very small second moments have more range. The default encoding is unchanged. The original encoding exceeded the mixed single-vs-dual weight tolerance on a heterogeneous test. Use the revised map for that comparison. Record the precision and optimizer flags with any experiment and keep them fixed across resume. The legacy checkpoint does not encode these settings. No convergence or long-run stability claim follows from a short timing run.

## Tests

```powershell
cargo test --locked --release --manifest-path spark/Cargo.toml --features cuda --lib --bins -- --test-threads=1
$env:SPARK_ADAM8_RMS = '1'
$env:SPARK_SMALL_BUCKETS = '1'
cargo test --locked --release --manifest-path spark/Cargo.toml --features cuda --lib -- --ignored --nocapture --test-threads=1
Remove-Item Env:SPARK_SMALL_BUCKETS,Env:SPARK_ADAM8_RMS -ErrorAction SilentlyContinue
cargo test --locked --release --features cuda,spark12 --lib gpu_gated_delta::tests -- --test-threads=1
```

The ignored CUDA tests require two devices. The tiny model exercises masking, uneven splits, repeated rows, all MTP depths, full replica checksums, restart, nonfinite rollback and worker errors. The FP8 verifier checks the six matrix products at 2,048 and 1,056 rows. The latter leaves a half-full 64-row tile in the fused backward packer. Both cases check distinct scales, signed weights, overwrite and accumulation.
