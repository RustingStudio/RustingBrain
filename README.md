# RustingBrain 6.1

Rust language model training on CPU and CUDA, with an experimental XLA backend for dense attention models.

This branch is a standalone source snapshot for the Kaze training recipes. It includes the language model implementation, training kernels, checkpoint readers and writers, unit tests and small compatibility fixtures. The image and video pipelines, their examples and the development history are outside this snapshot. The library version is 6.1.0. Use the Git dependency below for this branch.

## Use from Rust

```toml
[dependencies]
rusting_brain = { git = "https://github.com/RustingStudio/RustingBrain.git", branch = "kaze-6.1" }
```

Commit your Cargo.lock to keep the resolved revision. Start with Rust 1.88 or later.

```rust
use rusting_brain::{Optimizer, TransformerLm};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut model = TransformerLm::builder()
        .vocab_size(256)
        .d_model(64)
        .n_layers(2)
        .heads(4, 4, 16)
        .d_ff(128)
        .moe_layers([])
        .max_seq_len(32)
        .optimizer(Optimizer::adam_with_weight_decay(0.001, 0.1))
        .seed(42)
        .build()?;
    let ids = [1u32, 4, 8, 15, 16, 23, 42];
    model.train_step(&[ids.as_slice()])?;
    println!("Updates completed: {}", model.optimizer_step());
    Ok(())
}
```

## Backend coverage

| Backend | What to use it for |
|---|---|
| CPU (default) | Model construction, training, inference and correctness tests |
| `cuda` | Kaze training with Gated DeltaNet, MLA, window attention, routed layers, experts, MTP and sparse n-gram memory. Requires an NVIDIA driver, NVRTC and cuBLAS at runtime. |
| `xla` | Single-device FP32 training with a PJRT plugin. Supports dense, tied, full attention with equal query and KV head counts. The routed Kaze models require the CPU or CUDA path. |

## Check the source

```bash
cargo test --locked --lib
cargo check --locked --features cuda,xla --tests
```

The second command checks compilation. Device tests need compatible hardware and libraries. See [the transformer implementation](src/transformer.rs), [CUDA backend](src/gpu_transformer.rs) and [XLA training step](src/xla/lm.rs).

## License

RustingBrain by Vasyl Trefilov. See [RustingBrain License 1.1](LICENSE.md). This snapshot narrows the module exports and test suite to the training library and replaces a machine-specific optional fixture path. It preserves the Kaze model and optimizer implementations.
