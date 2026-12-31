# Spark training in RustingBrain, TensorFlow and PyTorch

A single RTX 3060 12 GB trains the same randomly initialized Spark models
on one 512-token sequence at a time. Each step computes the loss, runs
backpropagation and updates the transformer weights. Rates count input
positions once, regardless of how often the model visits a shared block.

This comparison uses eager PyTorch. See the [compiled PyTorch follow-up](../docs/torch-compile.md)
for fresh runs with both eager execution and `max-autotune`.

## Training throughput

Median input positions per second on 30 December 2026. Each process ran
five warmup updates followed by five timed trials of five updates each.
The GPU synchronized at the end of every trial. Initialization, weight
export, graph tracing and warmup are outside the timed intervals.
The last two columns divide RustingBrain's median by each framework's
median before rounding. For example, on Spark 500M RustingBrain processed
51% more input positions per second than PyTorch and 81% more than TensorFlow.

| Model | RustingBrain | TensorFlow | PyTorch | vs TensorFlow | vs PyTorch |
|---|---:|---:|---:|---:|---:|
| SparkV1 10M | **25,003** | 9,921 | 7,273 | 2.52× | 3.44× |
| SparkV1.1 50M | **14,249** | 7,468 | 8,518 | 1.91× | 1.67× |
| SparkV1.2 200M | **5,249** | 2,895 | 3,459 | 1.81× | 1.52× |
| SparkV1.2 500M | **2,750** | 1,521 | 1,821 | 1.81× | 1.51× |

We ran one framework at a time on Linux with NVIDIA driver 620.85.02.
RustingBrain 6.1.0 used its release CUDA build with the `spark12` feature.
TensorFlow 2.22.1 used `tf.function` without XLA. PyTorch 2.12.1+cu130
used eager execution with scaled dot-product attention. The numbers
describe these implementations and settings. Compiler optimizations,
larger batches and different sequence lengths can change the ranking.

## Loss check

The table shows loss at update 30. The final column gives the largest
absolute difference between either Python implementation and RustingBrain
at the same step across all 30 updates. The 10M loss includes the auxiliary
prediction objective. Compare each model across frameworks.

| Model | RustingBrain | TensorFlow | PyTorch | Largest loss gap vs RustingBrain |
|---|---:|---:|---:|---:|
| SparkV1 10M | 11.71243 | 11.71250 | 11.71244 | 0.00054 |
| SparkV1.1 50M | 9.69764 | 9.69760 | 9.69769 | 0.00044 |
| SparkV1.2 200M | 9.63363 | 9.63326 | 9.63399 | 0.00077 |
| SparkV1.2 500M | 9.50870 | 9.50918 | 9.50897 | 0.00138 |

The [trial data](framework_trials.csv) include all 60 timed rates and 360
loss values. Similar losses on this short sequence are a check on the model
ports. They do not establish gradient equivalence or long-run convergence.

## What's in a step

- The [Rust driver](src/bin/frameworks.rs) initializes each model with seed
  2020 and exports the configuration and FP32 parameters in
  `TransformerLm::params_mut` order. Both [Python implementations](frameworks.py)
  read those same values. Every step reuses the same synthetic tokens and
  128-channel memory features. The token sequence has 511 next-token targets.
- Each model uses its own vocabulary, Gated DeltaNet layers, latent and local
  attention, shared blocks, memory projections and tied output weights.
  The Python implementations solve the delta recurrence in 64-token chunks.
  PyTorch uses scaled dot-product attention. TensorFlow uses masked matrix
  products and softmax.
- Every token takes all passes so learned early exits cannot change the
  amount of work. The 10M model runs its two shared blocks three times,
  routes to two of eight experts plus a shared expert, and predicts two
  additional horizons with a combined loss weight of 0.3. The other models
  run four shared blocks twice and use next-token loss only.
- Each implementation uses mixed precision with BF16 matrix products and
  FP32 master parameters. SGD at 0.0001 keeps the optimizer and its memory
  requirements comparable. No clipping, weight decay, balancing loss or
  router z-loss. Gradients flow through both memory fusions. The input
  features stay fixed, so the benchmark excludes hashing, table gathering
  and sparse table updates.
- The [actual pretraining runs](../docs/spark-training.md) used different
  optimizers, routing, window lengths and batch sizes. Use those measurements
  to estimate training time. This test measures one fixed workload and does
  not establish model quality or a general framework ranking.

## Reproduce

Run from the RustingBrain root on Linux with [CUDA](../INSTALL_CUDA.md).
We used Rust 1.95.0, Python 3.12 for TensorFlow with NumPy 2.2.6 and
Python 3.14 for PyTorch. Use separate environments and set `TF_PY`
and `TORCH_PY` to their Python executables. Both need NumPy. Check that
each can see the GPU. Run one process at a time with the card free of other
compute jobs. The 500M RustingBrain process used about 10,000 MiB in
the recorded run.
The fixtures need about 3.1 GB of disk. The Rust driver creates a new
directory for each size and refuses to overwrite an existing one.

```bash
set -euo pipefail
cargo build --locked --release --manifest-path spark/Cargo.toml --features cuda --bin frameworks
out=$(mktemp -d spark/target/frameworks.XXXXXX)
for size in 500 200 50 10; do
    spark/target/release/frameworks "$size" "$out/$size" | tee "$out/rust$size"
    "$TORCH_PY" spark/frameworks.py torch "$out/$size" | tee "$out/torch$size"
    TF_FORCE_GPU_ALLOW_GROWTH=true "$TF_PY" spark/frameworks.py tf "$out/$size" | tee "$out/tf$size"
done
python3 spark/framework_results.py "$out" > "$out/trials.csv"
```

[The summary script](framework_results.py) checks trial counts and finite
losses, reports the median rate and compares each step's loss with the
corresponding RustingBrain value. Trial zero records warmup losses only.
