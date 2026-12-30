# SparkV1.2

[500M CUDA trainer and throughput comparison](FIT500.md) · [500M multi-GPU and FP8 benchmarks](SPARK500_BENCH.md) | [200M reference](#200m-reference)

See [Spark training benchmarks](../docs/spark-training.md) for sustained
rates, the 200M routing experiment and 500M validation results.

[Compare RustingBrain, TensorFlow and PyTorch](FRAMEWORKS.md) on the
10M, 50M, 200M and 500M models with identical initial weights.

## 200M reference

This checkout contains the original `pretrain` CLI and a synchronous one- or two-GPU `curriculum` runner. Both use the local RustingBrain path. The model weights, training corpus and optimizer state stay outside Git.

**[Launch commands and measured GPU results](MULTI_GPU_RESULTS.md)** cover synthetic smoke, private verification, a bounded pilot, full training, resume and evaluation. The [implementation brief](MULTI_GPU.md) describes the design goals.

## Smoke test

From the repository root, use a recent stable Rust compiler, Python 3 and a working CUDA environment with NVRTC and cuBLAS. See [CUDA setup](../INSTALL_CUDA.md). Build on the machine that will run the binary.

```bash
cargo test --locked --lib --features spark12
cargo test --locked --manifest-path spark/Cargo.toml --release --features cuda
GPU=0 bash spark/smoke.sh
```

The smoke test creates deterministic synthetic tokens in a temporary directory, trains two updates at 8,192 tokens, reloads the full checkpoint, trains a third update and evaluates it. It cleans up the temporary files on exit. Allow at least 6 GB of temporary storage and check available VRAM. Change `GPU` to test another visible device. Real training data is unnecessary for this test.

## Architecture

[The fixed configuration](src/architecture.rs) defines 199,423,328 transformer parameters and 60,007,168 lookup values. The vocabulary has 16,384 entries with tied input and output weights. Each of the 16 blocks uses width 1,024 and a dense feed-forward width of 2,752.

- Six gated delta blocks, six global MLA blocks, four local grouped-query attention blocks with a 2,048-token window.
- Blocks 6–9 run once for all tokens. The router targets a second pass for half the tokens. The trainer enables the `spark12` library feature to use the mandatory pass's own residuals on CPU and CUDA. Preserve this setting when loading a checkpoint.
- Four heads each for bigrams and trigrams, 16 values per row and at least 468,750 rows per table. Memory enters before blocks 1 and 6. EOS and lookup padding use ID 16,379.
- Training lengths are 2,048, 4,096 and 8,192. The configured position ceiling is 32,768. Reliable long-context behavior still needs evaluation.

## Private data contract

The owner can provide a private data directory separately. Set `SPARK_DATA` to its absolute path. From the repository root, verify it against the public manifest.

```bash
manifest="$PWD/spark/plan/SHA256SUMS"
(cd "$SPARK_DATA" && sha256sum --strict -c "$manifest")
```

The three `packs/train-*.u16` files store little-endian IDs. Reserve `dev/` for validation. [The schedule](plan/slices.json) uses half-open ranges measured in positions. Its 40 slices contain 122,070 updates of 8,192 positions each. The 25,000-step preview counts toward the total. Use `curriculum` to enforce the bounds before shuffling. The reference CLI still shuffles whole files or their suffixes.

| Length | Windows | Positions | Updates |
|---|---:|---:|---:|
| 2,048 | 380,000 | 778,240,000 | 95,000 |
| 4,096 | 30,000 | 122,880,000 | 15,000 |
| 8,192 | 12,070 | 98,877,440 | 12,070 |

## Source

The trainer adapts [SparkTraining at 67e680d](https://github.com/RustingStudio/SparkTraining/tree/67e680d94dfde5364a7b4da06e60f956ea9ef50a) for SparkV1.2. The tokenizer is shared with SparkV1.1. The direct-first and CUDA loss changes are applied in the library itself. Ordinary pretraining leaves pair tags empty. The trainer source uses [Apache 2.0](LICENSE). RustingBrain and its modifications retain the [RustingBrain license](../LICENSE.md).
