# RustingBrain

Build, train and run neural networks in Rust. RustingBrain provides a
`Network` API for regression and classification, a `TransformerLm` API for
decoder-only language models, and pipelines for image and video generation.
You can train on CPU or CUDA, synchronize training across GPUs, or try
the experimental [TPU backend](#hardware-and-model-size).

[Crate](https://crates.io/crates/rusting_brain) · [API reference](https://docs.rs/rusting_brain) · [Tutorials](tutorials/README.md) · [Examples](examples/) · [Benchmarks](#training-benchmarks) · [Changelog](CHANGELOG.md)

## Install

Use Rust 1.88 or newer. Choose one command for your project.

```bash
cargo add rusting_brain                    # CPU
cargo add rusting_brain --features cuda    # NVIDIA GPU
```

The CPU and CUDA builds require no Python or C++ build step. CUDA kernels
compile at startup with NVRTC. See the [CUDA setup guide](INSTALL_CUDA.md)
for driver and toolkit requirements.

## Train a network

This example learns XOR on the CPU. Paste it into `src/main.rs` and run
`cargo run`.

```rust
use rusting_brain::{Activation, Dataset, Loss, Network, Optimizer, TrainConfig};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dataset = Dataset::new(
        vec![
            vec![0.0, 0.0],
            vec![0.0, 1.0],
            vec![1.0, 0.0],
            vec![1.0, 1.0],
        ],
        vec![vec![0.0], vec![1.0], vec![1.0], vec![0.0]],
    );

    let mut model = Network::builder()
        .input_size(2)
        .dense(8, Activation::Tanh)
        .dense(1, Activation::Sigmoid)
        .loss(Loss::BinaryCrossEntropy)
        .optimizer(Optimizer::adam(0.05))
        .build();

    model.fit(
        &dataset,
        TrainConfig {
            epochs: 2_000,
            batch_size: 4,
            shuffle: true,
            seed: Some(11),
        },
    )?;

    for input in &dataset.inputs {
        println!("{input:?} -> {:.4}", model.predict(input)?[0]);
    }

    Ok(())
}
```

## What you can build

- **Dense networks.** Train on CSV, NumPy, IDX or image data. Choose CPU,
  CUDA or Metal for dense networks.
- **Language models.** Start with a dense decoder or combine grouped-query
  attention, latent attention, Gated DeltaNet and mixture-of-experts layers.
  Generate text with a KV cache and stream tokens as they arrive.
- **Training workflows.** Use mixed precision, gradient accumulation,
  clipping, learning-rate schedules, LoRA and resumable checkpoints.
  Stream corpora larger than memory.
- **Images and video.** Load FLUX, FLUX.2, Stable Diffusion and Wan 2.2
  weights from safetensors directories.
- **Model exchange.** [Import or export ONNX models](IMPORT_MODELS.md)
  and load Hugging Face tokenizers and checkpoints.

## Hardware and model size

The model sizes in the benchmarks are examples. How large a model you can
train depends on available memory, precision, optimizer state, sequence
length and batch size. Activation checkpointing trades extra computation
for lower memory use.

| Backend | What it supports |
|---|---|
| CPU | Default build for dense networks and transformer training. |
| CUDA | NVIDIA GPU training and inference with the `cuda` feature. |
| Multi-GPU CUDA | [Synchronous data parallelism](src/multi_gpu.rs) with host gradient exchange or optional `nccl`. The [reference trainer](spark/MULTI_GPU_RESULTS.md) supports one or two GPUs on one machine. |
| Metal | Dense networks on macOS with the `metal` feature. |
| TPU via XLA (experimental) | The `xla` feature exposes `TransformerLm::to_xla` through a PJRT plugin such as `libtpu.so`. The [training backend](src/xla/lm.rs) runs in FP32 on one device for dense causal decoders with tied embeddings and full multi-head attention. Hardware validation on TPU is pending. |

With data parallelism, each GPU holds a model replica and processes part
of the batch. The model must fit on each GPU. Gradient transfers can make
two GPUs slower than one, especially when the cards have different speeds.

## Training benchmarks

These benchmarks measure training on one RTX 3060 12 GB. Each framework
starts from the same weights for a given model and processes one 512-token
sequence per update using BF16 mixed precision and SGD. We report median
**input tokens per second** across five trials after warmup. Higher is better.

The first two tables use TensorFlow `tf.function` without XLA and eager
PyTorch. [Compiling PyTorch and TensorFlow](#3-compiled-pytorch-and-tensorflow-xla) changes the ranking.
Compare frameworks within a row. The models differ in size and work per token.

### 1. Standard dense transformer

Each of the 12 layers runs full causal self-attention and a dense SwiGLU
feed-forward network. Every token passes through each layer once.

| Model | RustingBrain | TensorFlow | PyTorch eager | vs TensorFlow | vs eager |
|---|---:|---:|---:|---:|---:|
| Dense 98M | **17,026** | 7,178 | 11,279 | 2.37× | 1.51× |

[Dense configuration, timings and loss checks](docs/dense.md) · [Earlier batch and sequence length results](docs/baseline.md#historical-dense-transformer-comparison-v200)

### 2. Hybrid architecture example

Spark uses RustingBrain to combine Gated DeltaNet with local and latent
attention. It reuses selected blocks at a fixed depth in this benchmark.
The 10M model also uses sparse experts in two blocks. The larger models
use dense feed-forward layers.

| Model | RustingBrain | TensorFlow | PyTorch eager | vs TensorFlow | vs eager |
|---|---:|---:|---:|---:|---:|
| SparkV1 10M | **25,003** | 9,921 | 7,273 | 2.52× | 3.44× |
| SparkV1.1 50M | **14,249** | 7,468 | 8,518 | 1.91× | 1.67× |
| SparkV1.2 200M | **5,249** | 2,895 | 3,459 | 1.81× | 1.52× |
| SparkV1.2 500M | **2,750** | 1,521 | 1,821 | 1.81× | 1.51× |

[Hybrid benchmark and loss checks](spark/FRAMEWORKS.md) · [SparkTraining (10M and 50M)](https://github.com/RustingStudio/SparkTraining) · [200M and 500M training code](spark/README.md)

In a separate [pretraining run](docs/spark-training.md), the 500M model
sustained **3,105 input tokens/s** over 2,856 updates with its optimized
training recipe. The table uses fixed settings for all three frameworks.

### 3. Compiled PyTorch and TensorFlow XLA

Median training tokens/s on one RTX 3060, using 512 tokens per SGD update.
RustingBrain used `RB_CUDA_AUTOTUNE=1` and `RB_CUDA_BF16_SWIGLU=1`.
The latter rounds additional intermediates to BF16. PyTorch used
`torch.compile(mode="max-autotune")` and TensorFlow used XLA.

| Model | RustingBrain | PyTorch compiled | TensorFlow XLA | RustingBrain vs. XLA |
|---|---:|---:|---:|---:|
| Dense 98M | **20,573** | 17,529 | 19,180 | +7.3% |
| Spark 10M | 28,177 | 512 (unstable) | **45,564** | -38.2% |
| Spark 50M | 18,477 | 16,047 | **21,162** | -12.7% |
| Spark 200M | 6,886 | 6,110 | **7,537** | -8.6% |
| Spark 500M | 3,685 | 3,019 | **3,688** | -0.1% |

Spark 500M was close. A repeat on the same weights measured 3,694 tokens/s
for RustingBrain and 3,648 for XLA. These short runs do not establish a
consistent lead or predict time to convergence.

Spark 10M hit PyTorch’s recompilation limit and continued recording CUDA
graphs during timing in a diagnostic run. Its compiled rate is unstable.
The RTX 3060 has too few streaming multiprocessors for Inductor’s GEMM
autotuner. See [compiler settings, loss checks and reproduction steps](docs/torch-compile.md).

## Train a language model on CUDA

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

## Text to image

Enable `images` and place the model directory under `models/`.

```rust
use rusting_brain::pipeline::ImagePipeline;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut pipeline = ImagePipeline::load("models/FLUX.2-klein-4B")?;
    let image = pipeline.generate("a lighthouse in fog", 1024, 1024, Some(7), |_, _| true)?;
    rusting_brain::vae::save_png(&image, "lighthouse.png")?;
    Ok(())
}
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

## Contributing

See the [contribution guide](CONTRIBUTING.md) for local tests and benchmark
reporting. [Open an issue](https://github.com/RustingStudio/RustingBrain/issues/new)
with a small reproducer, your RustingBrain version and hardware details.

## License

The RustingBrain License 1.1 includes a restriction on training by Anthropic.
You may use, modify and distribute RustingBrain and sell projects
built with it, but do not sell RustingBrain itself. See
[LICENSE.md](LICENSE.md).
