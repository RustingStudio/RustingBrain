# CUDA training with RustingBrain, PyTorch and TensorFlow

## Compiled frameworks on the RTX 3060

Median training tokens/s. Higher is better. The last two columns show how much faster (+) or slower (−) tuned RustingBrain was than each compiled framework.

| Model | RustingBrain previous | RustingBrain tuned | PyTorch eager | PyTorch compiled | TensorFlow | TensorFlow XLA | vs. PyTorch compiled | vs. TF XLA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense 98M | 19,951 | **20,573** | 10,942 | 17,529 | 7,027 | 19,180 | +17.4% | +7.3% |
| Spark 10M | 26,242 | 28,177 | 8,345 | 512 (unstable) | 10,081 | **45,564** | — | -38.2% |
| Spark 50M | 16,097 | 18,477 | 8,425 | 16,047 | 7,495 | **21,162** | +15.1% | -12.7% |
| Spark 200M | 6,110 | 6,886 | 3,450 | 6,110 | 2,858 | **7,537** | +12.7% | -8.6% |
| Spark 500M | 3,340 | 3,685 | 1,828 | 3,019 | 1,527 | **3,688** | +22.1% | -0.1% |

The [trial data](../spark/cuda_training_trials.csv) include warmup losses and
five timed trials per run. Both RustingBrain builds used `RB_CUDA_AUTOTUNE=1`.
The previous build was a local intermediate build based on `5b2eab8`
(binary SHA-256 prefix `691dd1fe4b6f`). The tuned build also enabled
`RB_CUDA_BF16_SWIGLU=1`. The two builds exported identical configurations
and weights. The largest absolute loss difference across 30 updates per
model was 0.001012. PyTorch and TensorFlow measurements used earlier
runs on the same seeded fixtures.

In a separate Spark 500M run, RustingBrain reached 3,694 tokens/s and XLA
reached 3,648 on the weights exported by that run. The CSV labels these
runs `after_repeat` and `xla_repeat`. The ranking changed between runs.

To repeat the tuned comparison, build the current checkout and create a fresh output directory. Run the TensorFlow commands
in a Python environment with TensorFlow 2.22.1 and GPU support.

```bash
set -euo pipefail
cargo build --locked --release --manifest-path spark/Cargo.toml --features cuda --bin frameworks
out=$(mktemp -d "$PWD/spark/target/tuned.XXXXXX")
export TF_FORCE_GPU_ALLOW_GROWTH=true OMP_NUM_THREADS=4
export TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=2
export XLA_FLAGS="--xla_gpu_cuda_data_dir=/opt/cuda --xla_gpu_autotune_level=4"
for size in 500 98 200 50 10; do
    RB_CUDA_AUTOTUNE=1 RB_CUDA_BF16_SWIGLU=1 spark/target/release/frameworks "$size" "$out/tuned$size"
    python3 -u spark/frameworks.py tf "$out/tuned$size"
    python3 -u spark/frameworks.py tf "$out/tuned$size" --compile
done
```

## Earlier PyTorch comparison

On 31 December 2026 we reran the [dense decoder](dense.md) and
[Spark models](../spark/FRAMEWORKS.md) on one RTX 3060 12 GB.
We compared the previous RustingBrain build (`f974dac`) with the new
opt-in CUDA path. We checked that the two builds exported identical
weights and model configurations byte for byte, then ran both PyTorch
modes on those weights. Rates count input tokens per second. Each token
counts once, even when a model reuses a layer.

| Model | Rust before | Rust tuned | Change | PyTorch eager | PyTorch compiled |
|---|---:|---:|---:|---:|---:|
| Dense 98M | 17,836 | 19,900 | +11.6% | 10,942 | 17,529 |
| Spark 10M | 25,506 | 25,540 | +0.1% | 8,345 | 512 (unstable) |
| Spark 50M | 15,009 | 15,339 | +2.2% | 8,425 | 16,047 |
| Spark 200M | 5,481 | 5,877 | +7.2% | 3,450 | 6,110 |
| Spark 500M | 2,869 | 3,205 | +11.7% | 1,828 | 3,019 |

The change column compares the two RustingBrain medians. These short
SGD runs measure throughput on a fixed workload. The
[pretraining measurements](spark-training.md) use a different recipe.

[Trial data and losses](../spark/torch_compile_trials.csv) include all
30 updates per run. Trial zero contains the five warmup losses. The table
uses the median of the next five trials, each with five updates and a GPU
synchronization at the end. Startup and initial compilation are excluded.

## What RustingBrain optimized

Set `RB_CUDA_AUTOTUNE=1` before creating the CUDA context. For large
BF16 products with FP32 or BF16 outputs, the library times cuBLASLt candidates
on scratch storage and caches a plan for each shape, transpose and
stride combination and output type. The cache holds up to 64 plans per context.
It uses a 32 MiB workspace and up to 64 MiB more during tuning. A shape
with no usable plan takes the existing cuBLAS path.

For single-batch SGD, `train_step_batch` and `train_step_batch_memory`
can combine a projection’s weight gradient and optimizer update.
The matrix product writes the updated FP32 weight into gradient storage.
Repeated passes add their contributions there, so all input gradients
still use the original weights. The optimizer swaps buffers only at the
end of the step. The different order of FP32 additions can change rounding.

Gradient accumulation, clipping, multi-GPU reduction and other optimizers
keep separate updates. Only single-batch SGD was benchmarked here.
Tuning is off by default because it adds startup time and memory use,
and a short or variable-shape workload may see little benefit.

### Subsequent CUDA changes

The earlier PyTorch comparison predates these changes. On SM 8.6, Gated DeltaNet
specializes 64-token chunks for key/value dimensions 32/96 and 64/128.
When each chunk has its own backward scratch slot, the reverse scan
stores the innovation gradient there for the next kernel. Partial chunks
and larger grids retain the general backward path.

For the experimental SwiGLU path, set both `RB_CUDA_AUTOTUNE=1` and
`RB_CUDA_BF16_SWIGLU=1` before creating a BF16 context. With at least
256 rows and an intermediate width divisible by four, eligible dense
layers store the gate and up projections and the hidden gradient in BF16.
This adds rounding. Check convergence on your workload before enabling
it for long runs. The Gated DeltaNet training cache also retains extra
intermediates to avoid recomputing them during backpropagation.

## What PyTorch compiled

We passed the loss function, including the model forward pass, to
`torch.compile(loss, mode="max-autotune")`. AOTAutograd generates the
backward computation. Gradient clearing and the foreach SGD update stay
outside the compiled function. Both are included in the timings. The
[PyTorch migration guide](https://docs.pytorch.org/docs/stable/func.migrating.html#functorch-compile)
recommends `torch.compile` for the old `functorch.compile` API.

Inductor reported `Not enough SMs to use max_autotune_gemm mode` on
this GPU. The mode was enabled, but the card has too few streaming
multiprocessors for that matrix multiplication tuning path.

In a separate diagnostic run on the dense model and Spark 50M,
200M and 500M, Inductor recorded
one forward graph and one backward graph during warmup. No further
recordings appeared in the timed trials. A separate probe
counted 58 CUDA graph replay calls over 30 updates for each of those
four models.

### Why Spark 10M is different

Spark 10M routes tokens to sparse experts. The number of rows assigned
to each expert can change between updates. Dynamo hit its default
recompilation limit of eight for `block`, so only parts of the model
compiled. In a diagnostic run, PyTorch logged 1,505 additional graph
recordings during the 25 timed updates. All table measurements ran with
verbose logging off. The five trials ranged from 347 to 1,386 tokens/s.
These rates include overhead from changing shapes and give no reliable
estimate of steady throughput.

## What each run measures

The Rust driver exports identical starting weights for both PyTorch runs.
Each step reuses one synthetic 512-token sequence, computes the loss and
gradients, and updates FP32 weights with SGD at 0.0001. Matrix products
use BF16 mixed precision. Spark runs every shared pass with fixed memory
features. Memory table lookups and sparse table updates are excluded.
The model links above give the architecture and loss details.

Across all five models, the largest absolute loss difference at the same
step was 0.000784 between the Rust builds and less than 0.0012 between
the optimized Rust build and either PyTorch mode. This checks
for obvious discrepancies on a short sequence. It cannot establish
long-run convergence or time to reach a target quality.

## Reproduce

Run from the repo root on Linux with [CUDA](../INSTALL_CUDA.md), NumPy,
and a free GPU. We used NVIDIA driver 620.85.02, Rust 1.95.0,
RustingBrain 6.2.0 before and after the CUDA changes, Python 3.14 and PyTorch 2.12.1+cu130.

```bash
set -euo pipefail
export TORCHINDUCTOR_COMPILE_THREADS=5 OMP_NUM_THREADS=4
mkdir -p spark/target
out=$(mktemp -d "$PWD/spark/target/compile.XXXXXX")
git worktree add --detach "$out/before" f974dac
cargo build --locked --release --manifest-path "$out/before/spark/Cargo.toml" --features cuda --bin frameworks
git worktree add --detach "$out/earlier" 5b2eab8
cargo build --locked --release --manifest-path "$out/earlier/spark/Cargo.toml" --features cuda --bin frameworks
for size in 500 98 200 50 10; do
    "$out/before/spark/target/release/frameworks" "$size" "$out/old$size" > "$out/base$size"
    RB_CUDA_AUTOTUNE=1 "$out/earlier/spark/target/release/frameworks" "$size" "$out/$size" > "$out/rust$size"
    cmp "$out/old$size/config.json" "$out/$size/config.json"
    cmp "$out/old$size/weights.bin" "$out/$size/weights.bin"
    python3 -u spark/frameworks.py torch "$out/$size" > "$out/eager$size"
    python3 -u spark/frameworks.py torch "$out/$size" --max-autotune > "$out/max$size"
done
git worktree remove "$out/before"
git worktree remove "$out/earlier"
python3 spark/framework_results.py --pytorch --before "$out" > "$out/trials.csv"
```

### Verify CUDA graph replay separately

Set `TORCH_LOGS=perf_hints,cudagraphs` for a diagnostic run to see
which regions PyTorch recorded. To count actual
replay calls, repeat a run with the following probe. Keep its timings
out of the results. A single step can replay multiple graphs.

```bash
python3 - torch "$out/98" --max-autotune <<'PY'
import runpy
import torch

original = torch.cuda.CUDAGraph.replay
count = 0

def replay(self):
    global count
    original(self)
    count += 1

torch.cuda.CUDAGraph.replay = replay
runpy.run_path("spark/frameworks.py", run_name="__main__")
print("replays", count)
PY
```
