# RustingBrain

**SparkV1.2** · [500M grouped CUDA trainer](spark/FIT500.md) · [200M trainer](spark/README.md) · [One- and two-GPU results](spark/MULTI_GPU_RESULTS.md)

RustingBrain is a deep-learning library written in Rust. Its examples range
from a two-layer XOR network to training SparkV1.2 500M on one RTX 3060.

The CPU and CUDA paths need no Python or C++ build step. The CUDA
kernels are compiled at startup by NVRTC and the rest is Rust.

## New in 6.2

The [Spark 200M trainer](spark/MULTI_GPU_RESULTS.md) can synchronize
updates across two CUDA devices on one machine. The 500M trainer groups
documents by length to reduce GPU batches. The [500M benchmark](spark/SPARK500_BENCH.md)
also supports a second GPU and experimental single-device FP8 kernels.

## Language models

Language models can combine Gated DeltaNet, multi-head latent attention
and local attention in one decoder. The trainer also supports shared blocks
with learned depth routing, n-gram memory and multi-token prediction.
The experimental `xla` backend supports a subset of dense attention models.

## Training Spark on one RTX 3060

We trained Spark from scratch on a 12 GB desktop GPU. SparkV1.1 50M
processed **2.024 billion input positions in 27.09 hours** of pretraining
updates. SparkV1.2 500M sustained **3,105 positions/s** across updates
10,113–12,968 with the optimized 12 GB configuration.

| Pretraining run | Updates | Input positions | Update hours | Positions/s |
|---|---:|---:|---:|---:|
| SparkV1 10M | 556,201 | 2,278,192,640 | 13.45 | 47,063 |
| SparkV1.1 50M | 494,141 | 2,024,001,536 | 27.09 | 20,751 |
| SparkV1.2 200M pilot | 15,000 | 245,760,000 | 10.68 | 6,392 |
| SparkV1.2 500M optimized | 2,856 | 46,792,704 | 4.19 | 3,105 |

Rates count input tokens once and exclude validation and saves. The
[training report](docs/spark-training.md) includes wall time for the 200M
pilot, the cost of repeating blocks, and 500M validation loss by source.
The [Spark trainers](spark/README.md) use the local library. For a
same-checkpoint comparison, see how [grouping document fragments](spark/FIT500.md)
raised throughput from 1,753 to 2,604 positions/s on the same five updates.

## Spark training across frameworks

Spark combines Gated DeltaNet layers with local and global attention.
It can send selected tokens through the same blocks again. The 10M model
uses sparse experts in two blocks. The larger models use dense feed-forward
layers throughout.

The table shows median input positions per second on one RTX 3060 12 GB.
The last two columns divide RustingBrain throughput by each baseline. All three
implementations start from the same weights and run the same 512-token
sequence with BF16 mixed precision, fixed depth and SGD. TensorFlow uses
`tf.function` without XLA and PyTorch runs in eager mode.

| Model | RustingBrain | TensorFlow | PyTorch | vs TensorFlow | vs PyTorch |
|---|---:|---:|---:|---:|---:|
| SparkV1 10M | **25,003** | 9,921 | 7,273 | 2.52× | 3.44× |
| SparkV1.1 50M | **14,249** | 7,468 | 8,518 | 1.91× | 1.67× |
| SparkV1.2 200M | **5,249** | 2,895 | 3,459 | 1.81× | 1.52× |
| SparkV1.2 500M | **2,750** | 1,521 | 1,821 | 1.81× | 1.51× |

The [benchmark and loss checks](spark/FRAMEWORKS.md) cover five timed
trials per model and framework. The pretraining figures above use the
original training recipes, including dynamic routing and lookup updates.

## Dense transformer comparison

Training tokens per second for the same 101.7M-parameter transformer, mixed
precision on every side, `torch.compile` for PyTorch and XLA for TensorFlow, on
one idle RTX 3060 12 GB:

| batch × seq | RustingBrain | TensorFlow | PyTorch |
|---|---|---|---|
| 1 × 512  | 13071 | 15560 | 9607  |
| 1 × 1024 | **16352** | 15652 | 12235 |
| 4 × 512  | 22045 | 22412 | 17993 |
| 4 × 1024 | **21787** | 20063 | 20544 |
| 8 × 512  | 22926 | 23906 | 21366 |

Single GPU, one architecture family. Other shapes are in
[docs/baseline.md](docs/baseline.md).

## Features

- **Language models**: decoder-only transformers with grouped-query attention,
  rotary positions, RMSNorm, SwiGLU, flash attention and mixture-of-experts
  layers.
- **Training**: mixed precision, gradient accumulation, clipping, schedules,
  LoRA, resumable checkpoints, corpora larger than memory.
- **Inference**: KV-cached and streaming generation, samplers, int8 weights.
- **Images and video**: FLUX, FLUX.2, Stable Diffusion 1.x to 3 and Wan 2.2,
  loaded from the published safetensors directory.
- **Dense networks**: regression and classification with CSV, `.npy`, IDX and
  image-folder loaders.
- **Backends**: CPU, CUDA, and Metal for dense networks.
- **Interop**: ONNX import and export, Hugging Face tokenizers and checkpoints.

## Install

Use Rust 1.88 or newer. Choose one of the following commands.

```bash
cargo add rusting_brain                    # CPU only
cargo add rusting_brain --features cuda    # NVIDIA GPU
```

The crate builds and tests with no GPU present. Driver and toolkit setup is in
[INSTALL_CUDA.md](INSTALL_CUDA.md). Other features: `onnx`, `images`, `metal`.

## A language model

```rust
use rusting_brain::{Optimizer, TransformerLm};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut model = TransformerLm::builder()
        .vocab_size(32_000)
        .d_model(512)
        .n_layers(8)
        .heads(8, 2, 64)          // 8 query heads, 2 key/value heads
        .d_ff(1408)
        .experts(8, 2)            // 8 experts, 2 active per token
        .moe_layers(2..8)         // layers 0 and 1 stay dense
        .max_seq_len(1024)
        .optimizer(Optimizer::adam(3e-4))
        .seed(42)
        .build()?;

    model.set_mixed_precision(true);
    model.to_cuda(0, 9_000)?;     // device 0, 9000 MiB budget; skip for CPU

    let batch: Vec<Vec<u32>> = vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]];
    let loss = model.train_step(&batch)?;
    println!("loss {:.4}", loss.lm_loss);
    Ok(())
}
```

## A dense network

```rust
let mut model = Network::builder()
    .input_size(2)
    .dense(8, Activation::Tanh)
    .dense(1, Activation::Sigmoid)
    .loss(Loss::BinaryCrossEntropy)
    .optimizer(Optimizer::adam(0.05))
    .build();

model.fit(&data, TrainConfig { epochs: 2_000, batch_size: 4, shuffle: true, seed: Some(42) })?;
println!("{:?}", model.predict(&[1.0, 0.0])?);
```

## Text to image

```rust
let mut pipeline = ImagePipeline::load("models/FLUX.2-klein-4B")?;
let image = pipeline.generate("a lighthouse in fog", 1024, 1024, Some(7), |_, _| true)?;
rusting_brain::vae::save_png(&image, "lighthouse.png")?;
```

## Learn more

The [tutorials](tutorials/README.md) are an eighteen-chapter course with
runnable code for each chapter.

| Topic | Chapter |
|---|---|
| Loading and preparing data | [4](tutorials/4_data.md) |
| Training loop, evaluation, saving | [7](tutorials/7_training_loop.md), [8](tutorials/8_evaluation.md), [9](tutorials/9_save_load.md) |
| CUDA | [11](tutorials/11_gpu_cuda.md) |
| ONNX import and export | [12](tutorials/12_import_models.md) |
| Tokenizers, generation, sampling | [14](tutorials/14_language_model.md) |
| Mixture of experts | [15](tutorials/15_mixture_of_experts.md) |
| Long runs, resuming, instruction tuning | [16](tutorials/16_training_an_llm.md) |
| LoRA | [17](tutorials/17_lora_fine_tuning.md) |
| Text to image | [18](tutorials/18_text_to_image.md) |

## Examples

```bash
cargo run --example xor
cargo run --release --example language_model -- train --moe
cargo run --release --example language_model -- generate "the borrow checker"
cargo run --release --features images --example text_to_image -- \
    models/FLUX.2-klein-4B "a lighthouse in fog" out.png
cargo run --release --features cuda --example bench_train_step -- 4 1024 cuda
```

The rest are in [examples/](examples).

## Roadmap and testing

See [Contributing](CONTRIBUTING.md) for local checks and benchmark reporting.

The Spark 200M curriculum trainer supports one or two CUDA devices on
one machine. The 500M training run uses one GPU. The
[500M synthetic benchmark](spark/SPARK500_BENCH.md) supports two.
We welcome test results from more hardware configurations.
If you can help, [open an issue](https://github.com/RustingStudio/RustingBrain/issues/new)
with your GPU models, GPU count and whether you have access to multiple machines.

The language model trainer currently supports decoder-only models.
Encoder-decoder training is unavailable.

## License

RustingBrain License 1.1: use, modify and distribute it, and sell projects
built with it, but do not sell RustingBrain itself. See
[LICENSE.md](LICENSE.md).
