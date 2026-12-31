# Dense transformer training on CUDA

This benchmark measures one standard decoder-only transformer on an RTX 3060
12 GB. The [hybrid comparison](../spark/FRAMEWORKS.md) uses the same timing
protocol with different architectures. Both measure the speed of training
updates. They do not measure time to reach a target validation loss.

This comparison uses eager PyTorch. See the [compiled PyTorch follow-up](torch-compile.md)
for fresh runs with both eager execution and `max-autotune`.

## Results

Median input tokens per second on 30 December 2026. The loss gap is the
largest absolute difference from RustingBrain at the same update across all
30 steps, including warmup.

| Framework | Tokens/s | Timed trial range | Loss at step 30 | Max loss gap |
|---|---:|---:|---:|---:|
| RustingBrain 6.2.0 | 17,026 | 16,773–17,382 | 9.70163 | — |
| TensorFlow 2.22.1 | 7,178 | 7,145–7,187 | 9.70186 | 0.000230 |
| PyTorch 2.12.1+cu130 | 11,279 | 11,262–11,317 | 9.70173 | 0.000237 |

[Raw trial rates and per-step losses](../spark/dense_trials.csv) include
five warmup steps in trial zero, followed by five trials of five updates.
Each trial ends with GPU synchronization. Weight export, initialization
and graph tracing are outside the timed trials.

## Model and settings

- 97,536,768 parameters, 12 layers, width 768, 12 query and 12 key/value
  heads, head width 64. Every layer uses full causal attention, rotary
  positions, RMSNorm and a 2,048-wide dense SwiGLU network.
- Tied input and output embeddings with 16,384 vocabulary entries.
  No routed experts, repeated layers or external memory. The Rust driver
  explicitly disables the library builder's default mixture of experts.
- Each process starts from the same exported weights and uses the same
  synthetic 512-token sequence. Each update includes next-token loss,
  backpropagation and SGD at 0.0001. Rates count all 512 input positions.
- BF16 matrix products and FP32 master weights. RustingBrain uses its
  release CUDA build. TensorFlow uses `tf.function` without XLA and explicit
  masked attention. PyTorch uses eager execution and scaled dot-product
  attention. Compiler modes and batch size can change the ranking.
  The [historical 101.7M comparison](baseline.md#historical-dense-transformer-comparison-v200)
  used XLA and `torch.compile` on a different model.

## Reproduce

From the repository root, use the [CUDA setup](../INSTALL_CUDA.md) and
[Python environments](../spark/FRAMEWORKS.md#reproduce) for the framework
benchmarks. Set `TORCH_PY` and `TF_PY` to the corresponding Python
executables. Run each process separately on an idle GPU. Allow about
400 MB for the exported weights.

```bash
set -euo pipefail
cargo build --locked --release --manifest-path spark/Cargo.toml --features cuda --bin frameworks
out=$(mktemp -d spark/target/dense.XXXXXX)
spark/target/release/frameworks 98 "$out/98" | tee "$out/rust98"
"$TORCH_PY" spark/frameworks.py torch "$out/98" | tee "$out/torch98"
TF_FORCE_GPU_ALLOW_GROWTH=true "$TF_PY" spark/frameworks.py tf "$out/98" | tee "$out/tf98"
python3 spark/framework_results.py --dense "$out" > "$out/trials.csv"
```
