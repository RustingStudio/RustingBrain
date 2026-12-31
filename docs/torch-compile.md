# Training with PyTorch eager, torch.compile and RustingBrain

On 31 December 2026 we reran the [dense decoder](dense.md) and
[Spark models](../spark/FRAMEWORKS.md) on one RTX 3060 12 GB.
We measured the same workload before and after optimizing RustingBrain’s CUDA training path. We checked
that the exported weights and model configurations matched byte for
byte, then ran both PyTorch modes on those weights. Rates measure
input tokens per second. Each token counts once, even when a model
reuses a layer.

| Model | Rust before | Rust after | Change | PyTorch eager | PyTorch compiled |
|---|---:|---:|---:|---:|---:|
| Dense 98M | 17,242 | 18,102 | +5.0% | 11,137 | 17,700 |
| Spark 10M | 24,914 | 25,587 | +2.7% | 7,550 | 967 (unstable) |
| Spark 50M | 14,575 | 15,212 | +4.4% | 8,451 | 16,189 |
| Spark 200M | 5,272 | 5,581 | +5.8% | 3,505 | 6,120 |
| Spark 500M | 2,662 | 2,864 | +7.6% | 1,832 | 3,024 |

The change column compares the two RustingBrain medians. Large
projections now write gradients directly into the parameter buffers.
Repeated passes can share packed SwiGLU weights within one forward
pass, and Gated DeltaNet avoids redundant copies and zero fills.
The optimizer, BF16 settings and sequence length stayed the same.

[Trial data and losses](../spark/torch_compile_trials.csv) include all
30 updates per run. Trial zero contains the five warmup losses. The table
uses the median of the next five trials, each with five updates and a GPU
synchronization at the end. Startup and initial compilation are excluded.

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
verbose logging off. The five trials ranged from 255 to 1,328 tokens/s.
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
step was 0.000767 between the Rust builds and less than 0.0013 between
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
git worktree add --detach "$out/before" 6a90f11
cargo build --locked --release --manifest-path "$out/before/spark/Cargo.toml" --features cuda --bin frameworks
cargo build --locked --release --manifest-path spark/Cargo.toml --features cuda --bin frameworks
for size in 500 98 200 50 10; do
    "$out/before/spark/target/release/frameworks" "$size" "$out/old$size" > "$out/base$size"
    spark/target/release/frameworks "$size" "$out/$size" > "$out/rust$size"
    cmp "$out/old$size/config.json" "$out/$size/config.json"
    cmp "$out/old$size/weights.bin" "$out/$size/weights.bin"
    python3 -u spark/frameworks.py torch "$out/$size" > "$out/eager$size"
    python3 -u spark/frameworks.py torch "$out/$size" --max-autotune > "$out/max$size"
done
git worktree remove "$out/before"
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
