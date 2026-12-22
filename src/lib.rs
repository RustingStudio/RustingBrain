//! A deep-learning library in Rust, from a two-layer XOR network up to a
//! 300M-parameter transformer language model.
//!
//! There are two model types, and they share the matrix, optimizer, and
//! serialization code underneath:
//!
//! - [`Network`] — a dense feed-forward network for tabular regression and
//!   classification. Built with [`Network::builder`], trained with
//!   [`Network::fit`].
//! - [`TransformerLm`] — a decoder-only language model with grouped-query
//!   attention, rotary positions, RMSNorm, SwiGLU feed-forwards, and optional
//!   sparse mixture-of-experts layers. Built with [`TransformerLm::builder`],
//!   trained one batch at a time with [`TransformerLm::train_step`].
//!
//! # A language model in twenty lines
//!
//! ```no_run
//! use rusting_brain::{Optimizer, TransformerLm};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut model = TransformerLm::builder()
//!     .vocab_size(32_000)
//!     .d_model(512)
//!     .n_layers(8)
//!     .heads(8, 2, 64)          // 8 query heads, 2 key/value heads (GQA)
//!     .d_ff(1408)
//!     .experts(8, 2)            // 8 experts, 2 active per token
//!     .moe_layers(2..8)         // layers 0-1 stay dense
//!     .max_seq_len(1024)
//!     .optimizer(Optimizer::adam(3e-4))
//!     .seed(42)
//!     .build()?;
//!
//! println!("{}", model.parameter_counts());   // total vs. active
//!
//! let batch: Vec<Vec<u32>> = vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]];
//! let loss = model.train_step(&batch)?;
//! println!("loss {:.4}", loss.lm_loss);
//! # Ok(())
//! # }
//! ```
//!
//! # Generating text
//!
//! [`TransformerLm::generate`] prefills a per-layer [`MixerState`] with the prompt
//! and then decodes one token at a time, so the *n*-th token costs one row of
//! attention instead of *n*. [`Sampler`] decides which token that is.
//!
//! ```no_run
//! # use rusting_brain::{Sampler, TransformerLm};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! # let model = TransformerLm::builder().build()?;
//! # let prompt = [1u32, 2, 3];
//! let mut sampler = Sampler::temperature(0.8, Some(42)).top_k(40).top_p(0.95);
//! let generated = model.generate(&prompt, 50, &mut sampler)?;
//! # Ok(())
//! # }
//! ```
//!
//! [`TransformerLm::forward_cached`] is the cache underneath, for driving
//! decoding by hand.
//!
//! # Running on a GPU
//!
//! CUDA is an optional feature and is off by default; the crate builds and the
//! tests pass without a driver, a toolkit, or a device.
//!
//! ```bash
//! cargo check --features cuda
//! ```
//!
//! [`TransformerLm::to_cuda`] moves the parameters onto a device and every
//! later `train_step`, `forward_batch`, and `backward` runs there. The device
//! path is fail-closed: if the driver, cuBLAS, a kernel, an allocation, or a
//! numerical check fails, the call returns [`NetworkError`] rather than
//! silently falling back to the CPU.
//!
//! ```no_run
//! # use rusting_brain::TransformerLm;
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! # let mut model = TransformerLm::builder().build()?;
//! # #[cfg(feature = "cuda")] {
//! model.set_mixed_precision(true);      // BF16 GEMMs, FP32 master weights
//! model.to_cuda(0, 9_000)?;             // device 0, 9000 MiB budget
//! # }
//! # Ok(())
//! # }
//! ```
//!
//! Dense [`Network`]s use a separate device path,
//! [`TrainingBackend::Cuda`], or `metal_training` on Apple Silicon.
//!

pub mod accelerator;
pub mod activations;
pub mod attention;
pub mod batch;
pub mod causal_lm_loss;
pub mod checkpoint;
pub mod conv;
pub mod dataset;
pub mod ema;
pub mod embedding;
pub mod ffn;
pub mod gated_delta;
pub mod gated_delta_math;
pub mod gguf;
pub mod hf;
pub mod losses;
pub mod masked_lm;
pub mod matrix;
pub mod mixer;
pub mod mla;
pub mod moe;
pub mod mtp;
pub mod muon;
pub mod network;
pub mod ngram_memory;
pub mod norm;
pub mod optimizers;
pub mod param;
pub mod quantized;
pub mod recurrent;
pub mod rng;
pub mod rope;
pub mod safetensors;
pub mod sampling;
pub mod serialization;
pub mod shards;
pub mod token_file;
pub mod tokenizer;
pub mod transformer;
pub mod transformer_block;
#[cfg(feature = "xla")]
pub mod xla;

#[cfg(feature = "cuda")]
pub(crate) mod cuda_flash;
#[cfg(feature = "cuda")]
pub(crate) mod cuda_fp8;
#[cfg(feature = "cuda")]
pub(crate) mod cuda_gated_delta;
#[cfg(feature = "cuda")]
pub mod cuda_training;
#[cfg(feature = "cuda")]
pub(crate) mod cuda_w8a8;
#[cfg(feature = "cuda")]
pub(crate) mod gpu_cross;
#[cfg(feature = "cuda")]
pub(crate) mod gpu_gated_delta;
#[cfg(feature = "cuda")]
pub(crate) mod gpu_matrix;
#[cfg(feature = "cuda")]
pub(crate) mod gpu_mla;
#[cfg(feature = "cuda")]
pub(crate) mod gpu_model;
#[cfg(feature = "cuda")]
pub mod gpu_test;
#[cfg(feature = "cuda")]
pub mod gpu_transformer;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub mod metal_training;

pub mod onnx;
pub(crate) mod onnx_export;

/// The library version and the commit it was built from, such as
/// `3.0.0 (b46a6b4)`. Print it at startup: a binary built from an older
/// checkout then shows a hash that does not match `git rev-parse --short HEAD`.
/// The hash is `unknown` outside a git checkout.
pub const BUILD: &str = concat!(
    env!("CARGO_PKG_VERSION"),
    " (",
    env!("RUSTING_BRAIN_GIT_HASH"),
    ")"
);

#[cfg(test)]
#[test]
fn build_names_the_checkout() {
    let head = std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .unwrap();
    let head = String::from_utf8(head.stdout).unwrap();
    assert_eq!(
        BUILD,
        format!("{} ({})", env!("CARGO_PKG_VERSION"), head.trim())
    );
}

pub use accelerator::{
    AcceleratorDoctorReport, AcceleratorStats, TrainingSession, accelerator_doctor,
    estimate_tensor_memory_mib,
};
pub use activations::Activation;
pub use attention::{CrossAttentionCache, KvCache, MultiHeadAttention};
pub use batch::{Layout, TokenBatch};
pub use causal_lm_loss::{CausalLmLoss, TotalLoss, causal_lm_loss, causal_lm_loss_batch};
pub use checkpoint::{load as load_checkpoint, save as save_checkpoint};
pub use conv::{
    Conv2d, ConvCache, ConvGeometry, FeatureMap, GroupNorm, GroupNormCache, ImageBatch,
    TrainableConv2d, TrainableGroupNorm, pixel_shuffle, pixel_unshuffle, upsample_nearest,
};
#[cfg(feature = "cuda")]
pub use conv::{
    DeviceGroupNormCache, DeviceImageBatch, DeviceSpatialSoftmaxCache,
    global_avg_pool_backward_device, global_avg_pool_device, silu_backward_device, silu_device,
    spatial_softmax_backward_device, spatial_softmax_device,
};
#[cfg(feature = "cuda")]
pub use cuda_training::{CudaDoctorReport, CudaTrainingSession, CudaTrainingStats, cuda_doctor};
pub use dataset::{
    Augment, BatchCursor, BatchSource, Dataset, DatasetBatch, DatasetStream, JsonlStream,
    Standardizer,
};
pub use ema::Ema;
pub use embedding::Embedding;
pub use ffn::{GeluMlp, SwiGlu};
#[cfg(feature = "cuda")]
pub use gpu_transformer::GpuContext;
pub use losses::Loss;
pub use masked_lm::{MaskedBatch, masked_lm_loss};
pub use matrix::Matrix;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub use metal_training::{MetalTrainingSession, metal_doctor};
pub use mixer::{Mixer, MixerKind, MixerState};
pub use mla::{Mla, MlaCache, MlaConfig, MlaKvCache};
pub use moe::{Expert, MoeConfig, MoeLayer, Router};
pub use mtp::{MtpConfig, MtpHead};
pub use network::{
    CudaTrainingCheckpoint, Dense, DenseLayer, Network, NetworkBuilder, NetworkError, TrainConfig,
    TrainingBackend, TrainingHistory,
};
pub use ngram_memory::{MemoryFusion, NgramMemory, NgramMemoryConfig};
pub use norm::RmsNorm;
pub use optimizers::{Optimizer, Schedule, SpikeGuard};
pub use param::{CudaDevice, Linear, Lora, Param};
pub use rng::RunRng;
pub use rope::Rope;
pub use safetensors::{Dtype, SafeTensors, ShardedSafeTensors, TensorInfo};
pub use sampling::Sampler;
pub use shards::{Batch, BatchConfig, BatchStream, Corpus, Example, Shards};
pub use token_file::{TokenFile, TokenMix, TokenStream};
pub use tokenizer::{Bpe, Unigram};
pub use transformer::{
    AttentionGate, BatchDecoder, Decoder, DepthPolicy, ExitedRows, GateForm, LmFeatures,
    LoopConfig, LoraConfig, MAX_LOOP_COUNT, MAX_NGRAM_BUCKETS, MAX_NGRAM_ORDERS, MorConfig,
    NgramConfig, ParameterCounts, Precision, TransformerBuilder, TransformerConfig, TransformerLm,
    ngram_bucket,
};
pub use transformer_block::{FeedForward, TransformerBlock};
