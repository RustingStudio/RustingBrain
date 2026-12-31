//! Decoder-only transformer assembly: configuration, builder, and the model.

use crate::attention::{KvCache, causal_by_default};
use crate::batch::TokenBatch;
use crate::causal_lm_loss::{TotalLoss, add_z_loss, causal_lm_loss_batch, cross_entropy_rows};
use crate::embedding::Embedding;
use crate::gated_delta::{GatedDeltaConfig, GatedDeltaNet, sigmoid};
use crate::matrix::Matrix;
use crate::mixer::{Mixer, MixerKind, MixerState};
use crate::mla::{Mla, MlaConfig};
use crate::moe::{DEFAULT_AUX_LOSS_WEIGHT, DEFAULT_ROUTER_Z_LOSS_WEIGHT, MoeConfig};
use crate::mtp::{MtpCache, MtpConfig, MtpHead};
use crate::network::NetworkError;
use crate::ngram_memory::{FusionCache, MemoryFusion, NgramMemoryConfig};
use crate::norm::RmsNorm;
use crate::optimizers::Optimizer;
use crate::param::{Linear, Param};
use crate::rope::{Rope, RopeScaling};
use crate::transformer_block::{FeedForward, TransformerBlock, TransformerBlockCache};
use rand::{SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::path::Path;

/// Everything needed to lay out a decoder-only model.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    /// `n_heads` for plain multi-head attention, fewer for grouped-query.
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// Hidden width of the dense feed-forward layers.
    pub d_ff: usize,
    /// Hidden width of one expert, normally a fraction of `d_ff`.
    pub moe_d_ff: usize,
    pub num_experts: usize,
    pub experts_per_token: usize,
    /// Layer indices that use a MoE feed-forward. Everything else is dense,
    /// which is how real MoE models keep their first layers.
    pub moe_layers: Vec<usize>,
    /// One entry per layer, the mixer it has. Empty means attention in every
    /// layer, which is every model before 6.0.
    #[serde(default)]
    pub mixers: Vec<MixerKind>,
    /// The shape of every `MixerKind::Mla` layer. Required when one exists.
    #[serde(default)]
    pub mla: Option<MlaConfig>,
    /// The shape of every `GatedDelta` layer in `mixers`.
    #[serde(default)]
    pub gated_delta: Option<GatedDeltaConfig>,
    /// The multi-token-prediction head, absent by default.
    #[serde(default)]
    pub mtp: Option<MtpConfig>,
    pub shared_expert: bool,
    pub max_seq_len: usize,
    pub rope_base: f32,
    /// Stretches the rotary angles past the length the weights were trained
    /// at. Absent in checkpoints written before it existed.
    #[serde(default)]
    pub rope_scaling: Option<RopeScaling>,
    pub rmsnorm_eps: f32,
    /// Reuses the embedding matrix as the output projection.
    pub tie_embeddings: bool,
    /// Whether attention is causal. False is the encoder shape: every position
    /// reads the whole sequence, which is what a masked-language-model or a
    /// vision transformer wants and what generation cannot use.
    ///
    /// Defaults to true on load, so a checkpoint written before this existed
    /// restores as the decoder it was.
    #[serde(default = "causal_by_default")]
    pub causal: bool,
    pub aux_loss_weight: f32,
    pub router_z_loss_weight: f32,
    /// Set by [`TransformerLm::add_lora`]. Recorded here because it is what
    /// tells [`TransformerLm::load_bin`] to rebuild the adapters and re-freeze
    /// the base weights before it reads a file that holds both.
    #[serde(default)]
    pub lora: Option<LoraConfig>,
    /// Blocks that run more than once with the same weights, none by default.
    #[serde(default)]
    pub looping: Option<LoopConfig>,
    /// Router matrices of a MoE layer inside the loop, one per pass, so at
    /// least the loop count; MoE layers outside the loop have one. Kept apart
    /// from the count because [`TransformerLm::set_loop_count`] moves that.
    /// Absent before 6.1.
    #[serde(default = "one_moe_pass")]
    pub moe_passes: usize,
    /// Architecture additions trained through XLA, none by default.
    #[serde(default)]
    pub features: LmFeatures,
    /// Sliding-window attention in every `Attention` mixer: a query at
    /// position `i` reads keys `i - window + 1 ..= i`. `None`, the default and
    /// every model before 6.1, reads the whole prefix. MLA and Gated DeltaNet
    /// layers ignore it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attention_window: Option<usize>,
    /// Token-level depth routing over the looped blocks. `None`, the default
    /// and every model before 6.1, runs every token through every pass.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mor: Option<MorConfig>,
    /// Hashed n-gram tables fused into the stream (Engram). `None`, the
    /// default and every model before 6.1, has none. The tables live in an
    /// [`NgramMemory`](crate::ngram_memory::NgramMemory) beside the model;
    /// the fusion weights are model parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ngram_memory: Option<NgramMemoryConfig>,
}

/// Architecture additions on top of the dense decoder. The XLA backend
/// (`xla::lm`) trains and evaluates them; the host and CUDA forward passes do
/// not run them yet, so a model with any of them refuses to run there.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct LmFeatures {
    /// RMS-normalizes each head's queries and keys over `head_dim`, with a
    /// learned gain, before RoPE.
    pub qk_norm: bool,
    /// A sigmoid gate on the attention output, before the output projection,
    /// computed from the block's normalized input (Qiu et al. 2025).
    pub attention_gate: Option<AttentionGate>,
    /// From the second layer on, `values = a * values + (1 - a) * values of
    /// the first layer`, `a` learned per layer from 0.5 (ResFormer).
    pub value_residual: bool,
    /// Logits become `cap * tanh(logits / cap)`.
    pub logit_softcap: Option<f32>,
    /// Hashed n-gram embeddings added to the token embedding.
    pub ngram: Option<NgramConfig>,
}

/// How many gate values an attention layer has.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum AttentionGate {
    /// One per head.
    Head,
    /// One per head channel.
    Element,
}

/// One embedding table per window length, indexed by a hash of the window.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct NgramConfig {
    /// Window lengths, each at least 2: a window of 2 is the previous token
    /// and the current one.
    pub orders: Vec<usize>,
    /// Rows of each table.
    pub buckets: usize,
}

/// The table row of the `order` tokens ending at `ids[end]`. Positions before
/// the start of `ids` hash as an id no vocabulary has.
pub fn ngram_bucket(ids: &[u32], end: usize, order: usize, buckets: usize) -> usize {
    let mut hash = order as u64;
    for back in 0..order {
        let id = end
            .checked_sub(back)
            .map_or(u64::MAX, |i| u64::from(ids[i]));
        hash = (hash ^ id)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left(29);
    }
    (hash % buckets as u64) as usize
}

/// Runs blocks `start..start + len` `count` times in a row with the same
/// weights, which buys depth with compute instead of parameters.
///
/// The blocks before them (the prelude) and after them (the coda) run once.
/// `n_layers` counts distinct blocks: 2 prelude, 4 looped and 2 coda blocks
/// are `n_layers = 8`, and at `count = 4` every token passes 20 blocks.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct LoopConfig {
    pub start: usize,
    pub len: usize,
    pub count: usize,
}

/// Token-level depth routing over the looped blocks. Needs `looping` with `count >= 2`.
///
/// Pass `r` of the loop updates the tokens it selects as
/// `h <- h + g * L_r(h)`, `g = alpha * sigmoid(router_r . h)`, and leaves the
/// rest untouched; a token skipped at pass `r` skips every pass after it.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct MorConfig {
    /// Share of the tokens active at pass r-1 that take pass r, for r = 2..=count.
    pub shares: Vec<f32>,
    /// Momentum of the running quantile that sets the thresholds. It moves once
    /// per training micro-batch, not per optimizer step; the first 100
    /// micro-batches (the warm-up) take the batch quantile as it is.
    pub threshold_momentum: f32,
    /// Weight of the binary cross-entropy used with `DepthPolicy::TopK`. 0 otherwise.
    pub aux_weight: f32,
    /// Gate scale: g = alpha * sigmoid(router . h). 0.1, as the MoR code.
    pub alpha: f32,
    /// What the loop's mixers do with a real token not active at a pass.
    #[serde(default)]
    pub exited: ExitedRows,
    /// Weight of a pass's output for an active token.
    #[serde(default)]
    pub gate: GateForm,
}

/// What the loop's mixers do with a real row that is not active at a pass (section 1.5).
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq)]
pub enum ExitedRows {
    /// Read only: key, value and state write from its frozen stream.
    #[default]
    Visible,
    /// Absent: no key, no value, no state write (the paper's recursion-wise form).
    Hidden,
}

/// Weight of a pass's output for an active row.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq)]
pub enum GateForm {
    /// w = g (the MoR code).
    #[default]
    Plain,
    /// w = g - tau_r at passes 2 and up; zero at the threshold. Probe R3 only.
    AboveThreshold,
}

/// Which tokens take a routed pass. Run state, never serialized.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum DepthPolicy {
    /// score > threshold. Training also moves the threshold to the running quantile.
    #[default]
    Threshold,
    /// The paper's rule: the top share of each sequence by score. Training only;
    /// for probe R3 and intervention rule 5.
    TopK,
    /// Every token takes exactly this many passes; the gates are kept.
    Fixed(usize),
    /// Depth drawn at random at the configured shares. Evaluation only.
    Random(u64),
}

/// Training micro-batches whose thresholds are the batch quantile itself,
/// before the running average takes over. The unit is the micro-batch (one
/// training forward and backward), not the optimizer step: with gradient
/// accumulation over `n` micro-batches it ends after `100 / n` steps.
const THRESHOLD_WARMUP: usize = 100;

/// The most passes [`LoopConfig::count`] and `moe_passes` may ask for.
pub const MAX_LOOP_COUNT: usize = 64;
/// The most rows one [`NgramConfig`] table may have.
pub const MAX_NGRAM_BUCKETS: usize = 1 << 24;
/// The most orders one [`NgramConfig`] may list.
pub const MAX_NGRAM_ORDERS: usize = 8;

/// The shape of the low-rank adapters [`TransformerLm::add_lora`] attaches.
///
/// `rank` is the bottleneck width; 8 to 32 is the usual range, and the cost of
/// the adapters is `rank * (in + out)` per projection against the `in * out`
/// the projection itself costs. `alpha / rank` scales the adapter's output, so
/// raising the rank does not by itself raise how much the adapter moves the
/// model; the convention is `alpha == rank` or `alpha == 2 * rank`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct LoraConfig {
    pub rank: usize,
    pub alpha: f32,
    /// Seeds the initialization of the down-projections, so two runs that
    /// adapt the same base model the same way start from the same adapters.
    pub seed: u64,
}

impl LoraConfig {
    /// `alpha` defaults to `rank`, which is scale one.
    pub fn new(rank: usize) -> Self {
        Self {
            rank,
            alpha: rank as f32,
            seed: 0,
        }
    }

    pub fn alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

impl Default for TransformerConfig {
    /// A roughly 55M-total / 36M-active model: small enough to train on a CPU
    /// for experiments, large enough that the sparsity is visible.
    fn default() -> Self {
        Self {
            vocab_size: 32_000,
            d_model: 512,
            n_layers: 8,
            n_heads: 8,
            n_kv_heads: 2,
            head_dim: 64,
            d_ff: 1408,
            moe_d_ff: 352,
            num_experts: 8,
            experts_per_token: 2,
            moe_layers: (2..8).collect(),
            mixers: Vec::new(),
            mla: None,
            gated_delta: None,
            mtp: None,
            shared_expert: true,
            max_seq_len: 2048,
            rope_base: 10_000.0,
            rope_scaling: None,
            rmsnorm_eps: 1e-6,
            tie_embeddings: true,
            causal: true,
            aux_loss_weight: DEFAULT_AUX_LOSS_WEIGHT,
            router_z_loss_weight: DEFAULT_ROUTER_Z_LOSS_WEIGHT,
            lora: None,
            looping: None,
            moe_passes: 1,
            features: LmFeatures::default(),
            attention_window: None,
            mor: None,
            ngram_memory: None,
        }
    }
}

fn one_moe_pass() -> usize {
    1
}

impl TransformerConfig {
    // SparkV1.2 uses the stack's own residuals on its mandatory pass.
    // The 8K model and the routed expert pilot retain their original gates.
    pub(crate) fn direct_first(&self) -> bool {
        cfg!(feature = "spark12")
            && self.vocab_size == 16_384
            && self.moe_layers.is_empty()
            && self.mor.is_some()
    }

    /// Shapes of the parameters [`LmFeatures`] adds, in the order
    /// [`TransformerLm::extras`] holds them: per layer the query and key
    /// gains, the gate and (from the second layer on) the value mix, then one
    /// table per n-gram order.
    pub fn extra_shapes(&self) -> Vec<[usize; 2]> {
        let f = &self.features;
        let mut shapes = vec![];
        for layer in 0..self.n_layers {
            if f.qk_norm {
                shapes.extend([[1, self.head_dim]; 2]);
            }
            match f.attention_gate {
                Some(AttentionGate::Head) => shapes.push([self.n_heads, self.d_model]),
                Some(AttentionGate::Element) => {
                    shapes.push([self.n_heads * self.head_dim, self.d_model])
                }
                None => {}
            }
            if f.value_residual && layer > 0 {
                shapes.push([1, 1]);
            }
        }
        for _ in f.ngram.iter().flat_map(|ngram| &ngram.orders) {
            shapes.push([f.ngram.as_ref().unwrap().buckets, self.d_model]);
        }
        shapes
    }

    /// Total and per-token-active weights of [`Self::extra_shapes`]: a token
    /// reads one row of each n-gram table.
    fn extra_counts(&self) -> (usize, usize) {
        let total: usize = self
            .extra_shapes()
            .iter()
            .map(|[rows, cols]| rows * cols)
            .sum();
        let tables = self.features.ngram.as_ref().map_or(0, |n| n.orders.len());
        let unread = tables
            * self
                .features
                .ngram
                .as_ref()
                .map_or(0, |n| (n.buckets - 1) * self.d_model);
        (total, total - unread)
    }

    /// The index of the block each pass runs, in order: every block once, or
    /// with [`LoopConfig`] the looped ones `count` times between the rest.
    pub fn schedule(&self) -> Vec<usize> {
        let Some(looping) = self.looping else {
            return (0..self.n_layers).collect();
        };
        let end = looping.start + looping.len;
        (0..looping.start)
            .chain((0..looping.count).flat_map(move |_| looping.start..end))
            .chain(end..self.n_layers)
            .collect()
    }

    /// The loop pass of each entry of [`TransformerConfig::schedule`], 0-based,
    /// and 0 for the blocks outside the loop.
    pub fn schedule_passes(&self) -> Vec<usize> {
        let Some(looping) = self.looping else {
            return vec![0; self.n_layers];
        };
        let outside = self.n_layers - looping.len;
        (0..looping.start)
            .map(|_| 0)
            .chain((0..looping.count).flat_map(move |pass| std::iter::repeat_n(pass, looping.len)))
            .chain((looping.start..outside).map(|_| 0))
            .collect()
    }

    fn in_loop(&self, layer: usize) -> bool {
        self.looping
            .is_some_and(|looping| (looping.start..looping.start + looping.len).contains(&layer))
    }

    fn loops_moe(&self) -> bool {
        self.moe_layers.iter().any(|&layer| self.in_loop(layer))
    }

    /// Refuses a loop count above the router passes of a MoE layer in the loop.
    fn check_moe_passes(&self, count: usize) -> Result<(), NetworkError> {
        if self.loops_moe() && count > self.moe_passes {
            return Err(NetworkError::InvalidConfig(format!(
                "loop count {count} needs a router per pass, but MoE layers in the loop have moe_passes = {}",
                self.moe_passes
            )));
        }
        Ok(())
    }

    /// Refuses a loop count depth routing has no routers or shares for.
    fn check_mor_count(&self, count: usize) -> Result<(), NetworkError> {
        if let Some(mor) = &self.mor
            && !(2..=mor.shares.len() + 1).contains(&count)
        {
            return Err(NetworkError::InvalidConfig(format!(
                "depth routing needs a loop of 2 to {} passes (one share per pass after the \
                 first), got {count}",
                mor.shares.len() + 1
            )));
        }
        Ok(())
    }

    /// Depth routers the model holds: one per pass up to the most passes
    /// [`MorConfig::shares`] covers. None without depth routing.
    pub fn depth_routers(&self) -> usize {
        self.mor.as_ref().map_or(0, |mor| mor.shares.len() + 1)
    }

    pub fn validate(&self) -> Result<(), NetworkError> {
        for (name, value) in [
            ("vocab_size", self.vocab_size),
            ("d_model", self.d_model),
            ("n_layers", self.n_layers),
            ("n_heads", self.n_heads),
            ("n_kv_heads", self.n_kv_heads),
            ("head_dim", self.head_dim),
            ("d_ff", self.d_ff),
            ("max_seq_len", self.max_seq_len),
        ] {
            if value == 0 {
                return Err(NetworkError::InvalidConfig(format!(
                    "{name} must be non-zero"
                )));
            }
        }

        if !self.n_heads.is_multiple_of(self.n_kv_heads) || self.n_kv_heads > self.n_heads {
            return Err(NetworkError::InvalidConfig(format!(
                "n_heads ({}) must be a multiple of n_kv_heads ({})",
                self.n_heads, self.n_kv_heads
            )));
        }
        if let Some(cap) = self.features.logit_softcap
            && (cap.is_nan() || cap <= 0.0)
        {
            return Err(NetworkError::InvalidConfig(format!(
                "logit_softcap must be positive, got {cap}"
            )));
        }
        if let Some(ngram) = &self.features.ngram
            && (ngram.buckets == 0 || ngram.orders.iter().any(|&order| order < 2))
        {
            return Err(NetworkError::InvalidConfig(
                "n-gram tables need buckets and orders of at least 2".into(),
            ));
        }
        if let Some(ngram) = &self.features.ngram
            && (ngram.buckets > MAX_NGRAM_BUCKETS || ngram.orders.len() > MAX_NGRAM_ORDERS)
        {
            return Err(NetworkError::InvalidConfig(format!(
                "n-gram tables go up to {MAX_NGRAM_ORDERS} orders of {MAX_NGRAM_BUCKETS} buckets, \
                 got {} of {}",
                ngram.orders.len(),
                ngram.buckets
            )));
        }
        if !self.head_dim.is_multiple_of(2) {
            return Err(NetworkError::InvalidConfig(format!(
                "head_dim must be even for rotary embeddings, got {}",
                self.head_dim
            )));
        }
        if let Some(&layer) = self.moe_layers.iter().find(|&&l| l >= self.n_layers) {
            return Err(NetworkError::InvalidConfig(format!(
                "moe_layers names layer {layer}, but the model has {} layers",
                self.n_layers
            )));
        }
        if !self.moe_layers.is_empty() {
            self.moe_config().validate()?;
        }
        if !self.mixers.is_empty() && self.mixers.len() != self.n_layers {
            return Err(NetworkError::InvalidConfig(format!(
                "mixers lists {} layers, but the model has {}",
                self.mixers.len(),
                self.n_layers
            )));
        }
        if self.mixers.contains(&MixerKind::GatedDelta) {
            let Some(gated_delta) = &self.gated_delta else {
                return Err(NetworkError::InvalidConfig(
                    "GatedDelta mixers need a gated_delta config".into(),
                ));
            };
            gated_delta.validate()?;
            if !self.causal {
                return Err(NetworkError::InvalidConfig(
                    "a Gated DeltaNet layer is causal by construction".into(),
                ));
            }
        }
        if let Some(kind) = self.mixers.iter().find(|&&kind| {
            !matches!(
                kind,
                MixerKind::Attention | MixerKind::Mla | MixerKind::GatedDelta
            )
        }) {
            return Err(NetworkError::InvalidConfig(format!(
                "{kind:?} mixers are not built yet"
            )));
        }
        if self.mla_layers() > 0 {
            let Some(mla) = &self.mla else {
                return Err(NetworkError::InvalidConfig(
                    "Mla layers need TransformerConfig::mla".into(),
                ));
            };
            mla.validate()?;
            if !self.causal {
                return Err(NetworkError::InvalidConfig(
                    "Mla layers are causal only".into(),
                ));
            }
        }
        if let Some(mtp) = &self.mtp {
            mtp.validate()?;
            if mtp.mixer == MixerKind::Mla {
                let Some(mla) = &self.mla else {
                    return Err(NetworkError::InvalidConfig(
                        "an Mla mtp block needs TransformerConfig::mla".into(),
                    ));
                };
                mla.validate()?;
            }
            if !self.causal {
                return Err(NetworkError::InvalidConfig(
                    "multi-token prediction needs a causal model".into(),
                ));
            }
        }
        if let Some(looping) = self.looping
            && (looping.len == 0
                || looping.count == 0
                || looping.count > MAX_LOOP_COUNT
                || looping
                    .start
                    .checked_add(looping.len)
                    .is_none_or(|end| end > self.n_layers))
        {
            return Err(NetworkError::InvalidConfig(format!(
                "{looping:?} needs a non-empty range inside the model's {} layers and 1 to \
                 {MAX_LOOP_COUNT} passes",
                self.n_layers
            )));
        }
        if self.moe_passes == 0 || self.moe_passes > MAX_LOOP_COUNT {
            return Err(NetworkError::InvalidConfig(format!(
                "moe_passes must be 1 to {MAX_LOOP_COUNT}, got {}",
                self.moe_passes
            )));
        }
        if let Some(looping) = self.looping {
            self.check_moe_passes(looping.count)?;
        }
        if let Some(mor) = &self.mor {
            let Some(looping) = self.looping else {
                return Err(NetworkError::InvalidConfig(
                    "depth routing needs a loop (config.looping)".into(),
                ));
            };
            self.check_mor_count(looping.count)?;
            if mor.shares.len() >= MAX_LOOP_COUNT {
                return Err(NetworkError::InvalidConfig(format!(
                    "depth routing covers at most {MAX_LOOP_COUNT} passes, got {} shares",
                    mor.shares.len()
                )));
            }
            let valid = mor.shares.iter().all(|&share| share > 0.0 && share <= 1.0)
                && mor.alpha.is_finite()
                && mor.alpha > 0.0
                && (0.0..1.0).contains(&mor.threshold_momentum)
                && mor.aux_weight.is_finite()
                && mor.aux_weight >= 0.0;
            if !valid {
                return Err(NetworkError::InvalidConfig(format!(
                    "{mor:?} needs shares in (0, 1], alpha > 0, momentum in [0, 1) and aux_weight >= 0"
                )));
            }
        }
        if self.attention_window == Some(0) {
            return Err(NetworkError::InvalidConfig(
                "attention_window must be non-zero".into(),
            ));
        }
        if self.attention_window.is_some() && !self.causal {
            return Err(NetworkError::InvalidConfig(
                "a sliding attention window needs a causal model".into(),
            ));
        }
        if self.lora.is_some_and(|lora| lora.rank == 0) {
            return Err(NetworkError::InvalidConfig(
                "lora rank must be non-zero".into(),
            ));
        }
        if let Some(memory) = &self.ngram_memory {
            memory.validate(self.vocab_size)?;
            let points = &memory.fuse_before;
            if points.is_empty()
                || points.windows(2).any(|pair| pair[0] >= pair[1])
                || points.iter().any(|&block| block >= self.n_layers)
            {
                return Err(NetworkError::InvalidConfig(format!(
                    "fuse_before {points:?} must be increasing block indices below {}",
                    self.n_layers
                )));
            }
            if let Some(looping) = self.looping
                && let Some(&block) = points
                    .iter()
                    .find(|&&block| block > looping.start && block < looping.start + looping.len)
            {
                return Err(NetworkError::InvalidConfig(format!(
                    "a fusion point inside the loop must be its first block {}, not {block}",
                    looping.start
                )));
            }
        }

        Ok(())
    }

    /// Weights of the n-gram memory's fusion points; the tables are not
    /// counted, they are not model parameters.
    fn fusion_parameters(&self) -> usize {
        self.ngram_memory.as_ref().map_or(0, |memory| {
            let point = memory
                .token_width()
                .saturating_mul(self.d_model)
                .saturating_add(self.d_model)
                .saturating_mul(2)
                .saturating_add(self.d_model.saturating_mul(2));
            memory.fuse_before.len().saturating_mul(point)
        })
    }

    pub fn moe_config(&self) -> MoeConfig {
        MoeConfig {
            num_experts: self.num_experts,
            experts_per_token: self.experts_per_token,
            d_ff: self.moe_d_ff,
            shared_expert: self.shared_expert,
            aux_loss_weight: self.aux_loss_weight,
            router_z_loss_weight: self.router_z_loss_weight,
            passes: 1,
        }
    }

    /// [`TransformerConfig::moe_config`] with `layer`'s router passes:
    /// `moe_passes` inside the loop, one outside.
    pub fn moe_config_for(&self, layer: usize) -> MoeConfig {
        let passes = if self.in_loop(layer) {
            self.moe_passes
        } else {
            1
        };
        self.moe_config().with_passes(passes)
    }

    pub fn is_moe_layer(&self, layer: usize) -> bool {
        self.moe_layers.contains(&layer)
    }

    /// The mixer of `layer`.
    pub fn mixer(&self, layer: usize) -> MixerKind {
        self.mixers
            .get(layer)
            .copied()
            .unwrap_or(MixerKind::Attention)
    }

    fn mla_layers(&self) -> usize {
        self.mixers
            .iter()
            .filter(|&&kind| kind == MixerKind::Mla)
            .count()
    }

    /// Parameter counts derived from the configuration alone, so a caller can
    /// size a model before paying to build one.
    pub fn parameter_counts(&self) -> ParameterCounts {
        let query = self.d_model * self.n_heads * self.head_dim;
        let key_value = 2 * self.d_model * self.n_kv_heads * self.head_dim;
        let attention = 2 * query + key_value;
        let norms = 2 * self.d_model;

        let dense_ffn = 3 * self.d_model * self.d_ff;
        let expert = 3 * self.d_model * self.moe_d_ff;
        let shared = if self.shared_expert { expert } else { 0 };
        let router = self.num_experts * self.d_model;

        let moe_experts = self.num_experts * expert + shared;
        let moe_active = router + self.experts_per_token * expert + shared;

        let mut total = self.vocab_size * self.d_model + self.d_model;
        if !self.tie_embeddings {
            total += self.vocab_size * self.d_model;
        }
        let mut active = total;

        for layer in 0..self.n_layers {
            let mixer = match (self.mixer(layer), &self.mla, &self.gated_delta) {
                (MixerKind::Mla, Some(mla), _) => mla.num_parameters(self.d_model),
                (MixerKind::GatedDelta, _, Some(config)) => config.num_parameters(self.d_model),
                _ => attention,
            };
            total += mixer + norms;
            active += mixer + norms;
            if self.is_moe_layer(layer) {
                // Every pass's router counts, a token reads one at a time.
                total += self.moe_config_for(layer).passes * router + moe_experts;
                active += moe_active;
            } else {
                total += dense_ffn;
                active += dense_ffn;
            }
        }

        if let Some(mtp) = &self.mtp {
            let mixer = match (mtp.mixer, &self.mla) {
                (MixerKind::Mla, Some(mla)) => mla.num_parameters(self.d_model),
                _ => attention,
            };
            // Projection, its two input norms, then an ordinary dense block.
            let head = 2 * self.d_model * self.d_model + norms + mixer + norms + dense_ffn;
            total += head;
            active += head;
        }

        let (extra_total, extra_active) = self.extra_counts();
        // Depth routers, which every token reads.
        let routers = self.depth_routers() * self.d_model + self.fusion_parameters();
        ParameterCounts {
            total: total + extra_total + routers,
            active: active + extra_active + routers,
        }
    }
}

/// Total and per-token-active weight counts.
///
/// For a MoE model these differ by a lot, and both matter: total sets the
/// memory the model occupies, active sets what one forward pass costs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParameterCounts {
    pub total: usize,
    pub active: usize,
}

impl ParameterCounts {
    /// Total divided by active. One for a dense model, higher the sparser the
    /// routing.
    pub fn sparsity_ratio(&self) -> f32 {
        if self.active == 0 {
            return 0.0;
        }
        self.total as f32 / self.active as f32
    }
}

impl std::fmt::Display for ParameterCounts {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "{:.1}M total / {:.1}M active ({:.2}x)",
            self.total as f64 / 1e6,
            self.active as f64 / 1e6,
            self.sparsity_ratio()
        )
    }
}

/// Fluent configuration for [`TransformerLm`], in the style of
/// [`NetworkBuilder`](crate::network::NetworkBuilder).
///
/// It is a separate builder rather than an extension of `NetworkBuilder`
/// because the two describe different things: one is a list of dense layer
/// widths, the other a fixed block structure parameterized by head and expert
/// counts.
#[derive(Clone, Debug)]
pub struct TransformerBuilder {
    config: TransformerConfig,
    optimizer: Optimizer,
    seed: Option<u64>,
    mixed_precision: bool,
    z_loss: f32,
    checkpoint: Vec<bool>,
}

impl TransformerBuilder {
    pub fn new() -> Self {
        Self {
            config: TransformerConfig::default(),
            optimizer: Optimizer::adam(3e-4),
            seed: None,
            mixed_precision: true,
            z_loss: 0.0,
            checkpoint: Vec::new(),
        }
    }

    pub fn config(mut self, config: TransformerConfig) -> Self {
        self.config = config;
        self
    }

    pub fn vocab_size(mut self, vocab_size: usize) -> Self {
        self.config.vocab_size = vocab_size;
        self
    }

    pub fn d_model(mut self, d_model: usize) -> Self {
        self.config.d_model = d_model;
        self
    }

    pub fn n_layers(mut self, n_layers: usize) -> Self {
        self.config.n_layers = n_layers;
        self
    }

    pub fn heads(mut self, n_heads: usize, n_kv_heads: usize, head_dim: usize) -> Self {
        self.config.n_heads = n_heads;
        self.config.n_kv_heads = n_kv_heads;
        self.config.head_dim = head_dim;
        self
    }

    pub fn d_ff(mut self, d_ff: usize) -> Self {
        self.config.d_ff = d_ff;
        self
    }

    pub fn moe_d_ff(mut self, moe_d_ff: usize) -> Self {
        self.config.moe_d_ff = moe_d_ff;
        self
    }

    pub fn experts(mut self, num_experts: usize, experts_per_token: usize) -> Self {
        self.config.num_experts = num_experts;
        self.config.experts_per_token = experts_per_token;
        self
    }

    /// Layer indices that use a MoE feed-forward.
    pub fn moe_layers(mut self, layers: impl IntoIterator<Item = usize>) -> Self {
        self.config.moe_layers = layers.into_iter().collect();
        self
    }

    /// The mixer of every layer, one entry per layer. Unset, every layer has
    /// attention.
    pub fn mixers(mut self, kinds: impl IntoIterator<Item = MixerKind>) -> Self {
        self.config.mixers = kinds.into_iter().collect();
        self
    }

    /// The shape of the `MixerKind::Mla` layers.
    pub fn mla(mut self, config: MlaConfig) -> Self {
        self.config.mla = Some(config);
        self
    }

    /// The shape of the layers `mixers` names `GatedDelta`.
    pub fn gated_delta(mut self, config: GatedDeltaConfig) -> Self {
        self.config.gated_delta = Some(config);
        self
    }

    /// Runs a range of blocks several times with shared weights. See
    /// [`LoopConfig`].
    pub fn looping(mut self, config: LoopConfig) -> Self {
        self.config.looping = Some(config);
        self.config.moe_passes = config.count;
        self
    }

    /// Depth routing over the loop. See [`MorConfig`].
    pub fn mor(mut self, config: MorConfig) -> Self {
        self.config.mor = Some(config);
        self
    }

    /// Hashed n-gram memory fusion. See [`TransformerConfig::ngram_memory`].
    pub fn ngram_memory(mut self, config: NgramMemoryConfig) -> Self {
        self.config.ngram_memory = Some(config);
        self
    }

    /// Sliding-window attention. See [`TransformerConfig::attention_window`].
    pub fn attention_window(mut self, window: Option<usize>) -> Self {
        self.config.attention_window = window;
        self
    }

    /// Architecture additions trained through XLA. See [`LmFeatures`].
    pub fn features(mut self, features: LmFeatures) -> Self {
        self.config.features = features;
        self
    }

    /// Adds a multi-token-prediction head. See [`MtpConfig`].
    pub fn mtp(mut self, config: MtpConfig) -> Self {
        self.config.mtp = Some(config);
        self
    }

    pub fn shared_expert(mut self, shared_expert: bool) -> Self {
        self.config.shared_expert = shared_expert;
        self
    }

    pub fn max_seq_len(mut self, max_seq_len: usize) -> Self {
        self.config.max_seq_len = max_seq_len;
        self
    }

    pub fn rope_base(mut self, rope_base: f32) -> Self {
        self.config.rope_base = rope_base;
        self
    }

    pub fn rope_scaling(mut self, rope_scaling: Option<RopeScaling>) -> Self {
        self.config.rope_scaling = rope_scaling;
        self
    }

    pub fn rmsnorm_eps(mut self, rmsnorm_eps: f32) -> Self {
        self.config.rmsnorm_eps = rmsnorm_eps;
        self
    }

    /// Drops the causal mask, so every position reads the whole sequence.
    ///
    /// This is the encoder shape — BERT-style masked language modelling, or a
    /// vision transformer over patches. A bidirectional model cannot generate:
    /// appending a token changes the tokens before it, so the KV cache has
    /// nothing to cache and [`TransformerLm::generate`] reports that. Training
    /// it on the next-token loss would also be meaningless, because every
    /// position can see the token it is asked to predict.
    ///
    /// CUDA is decoder-only: the flash-attention kernel is causal, so
    /// `TransformerLm::to_cuda` reports that rather than training the wrong
    /// mask on a device.
    pub fn bidirectional(mut self, bidirectional: bool) -> Self {
        self.config.causal = !bidirectional;
        self
    }

    pub fn tie_embeddings(mut self, tie_embeddings: bool) -> Self {
        self.config.tie_embeddings = tie_embeddings;
        self
    }

    pub fn aux_loss_weight(mut self, weight: f32) -> Self {
        self.config.aux_loss_weight = weight;
        self
    }

    pub fn router_z_loss_weight(mut self, weight: f32) -> Self {
        self.config.router_z_loss_weight = weight;
        self
    }

    pub fn optimizer(mut self, optimizer: Optimizer) -> Self {
        self.optimizer = optimizer;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Lets the device path compute in reduced precision. **On by default**,
    /// and ignored by the CPU path, which is always FP32. Pass `false` to get
    /// a bit-comparable FP32 device run.
    ///
    /// Two things turn on together, and neither touches the parameters, the
    /// optimizer state or the gradients the optimizer consumes, all of which
    /// stay FP32:
    ///
    /// * Every cuBLAS GEMM runs on the tensor cores in TF32: storage stays
    ///   FP32 and the products still accumulate in FP32, but the two
    ///   multiplier inputs are rounded to a 10-bit mantissa first.
    /// * The language-model head — its input, its weight, its logits and both
    ///   of its gradient products — is computed in BF16, with the cross-entropy
    ///   reading and writing BF16 in place. The gradient that leaves the head
    ///   for the rest of the network is widened back to FP32, and the weight
    ///   gradient is accumulated into the FP32 gradient after every chunk
    ///   rather than summed in BF16.
    ///
    /// No loss scaling, and none is needed: both formats keep FP32's exponent
    /// range, so nothing underflows here that FP32 would have kept. That is
    /// the reason for BF16 over FP16.
    ///
    /// The cost is accuracy. A TF32 dot product carries roughly `2^-11`
    /// relative error per term against FP32's `2^-24`, and BF16 storage
    /// carries `2^-8`, so agreement with the FP32 path is around `1e-2`
    /// relative on a loss rather than `1e-4`. Over twenty steps of the 5.2M
    /// dense configuration at a 32k vocabulary the two loss curves still track
    /// each other to four decimal places, because the head's error is
    /// stochastic across 32000 logits rather than a systematic bias.
    ///
    /// The head is worth the casts because it is the only part of the step
    /// whose GEMMs are `vocab`-wide; it is about three quarters of all GEMM
    /// time. Measured on an RTX 3060 at batch 128, sequence 128, the flag is
    /// worth about 1.7x end to end (61k vs 104k tokens/s), which is why it is
    /// the default.
    pub fn mixed_precision(mut self, mixed_precision: bool) -> Self {
        self.mixed_precision = mixed_precision;
        self
    }

    /// Adds `weight * logsumexp(logits)^2` per predicted position to the
    /// training loss, which keeps the LM head's logits from drifting large
    /// and the softmax from saturating. PaLM used `1e-4`. The default of `0`
    /// leaves the loss untouched.
    ///
    /// The term is reported in [`TotalLoss::auxiliary_loss`] by
    /// [`TransformerLm::train_step`] and [`TransformerLm::accumulate_step`];
    /// [`TransformerLm::evaluate`] and the masked-language-model step leave
    /// it out. Like the precision, it is not saved with the model.
    pub fn z_loss(mut self, weight: f32) -> Self {
        self.z_loss = weight;
        self
    }

    /// Recomputes the listed blocks' forward pass during the backward pass
    /// instead of keeping their activations, so each of them holds only its
    /// input between the two. That costs about one more forward pass of those
    /// blocks per step and frees most of their activation memory, which is
    /// what lets a longer sequence or a bigger batch fit on the card.
    ///
    /// Indexes past the last block are ignored. It applies to training on the
    /// device; the host path and decoding keep everything. Like the precision,
    /// it is not saved with the model.
    pub fn checkpoint(mut self, blocks: impl IntoIterator<Item = usize>) -> Self {
        self.checkpoint = checkpoint_flags(blocks);
        self
    }

    /// Parameter counts for what this builder would produce.
    pub fn parameter_counts(&self) -> ParameterCounts {
        self.config.parameter_counts()
    }

    pub fn build(self) -> Result<TransformerLm, NetworkError> {
        TransformerLm::from_builder(self)
    }
}

/// One flag per block index up to the largest listed.
fn checkpoint_flags(blocks: impl IntoIterator<Item = usize>) -> Vec<bool> {
    let mut flags = Vec::new();
    for index in blocks {
        if flags.len() <= index {
            flags.resize(index + 1, false);
        }
        flags[index] = true;
    }
    flags
}

impl Default for TransformerBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// What [`TransformerLm::backward`] needs, and the auxiliary losses the forward
/// pass produced.
#[derive(Clone, Debug)]
pub struct TransformerCache {
    batch: TokenBatch,
    /// One cache per pass, and the block each pass ran.
    blocks: Vec<TransformerBlockCache>,
    schedule: Vec<usize>,
    final_input: Matrix,
    final_output: Matrix,
    auxiliary_loss: f32,
    /// One entry per loop pass under depth routing, empty otherwise.
    depth: Vec<DepthPass>,
    /// Whether the forward pass was a training one, whose backward moves the
    /// depth thresholds.
    depth_training: bool,
    /// The n-gram memory fused before each entry of `blocks`, and at which point.
    fused: Vec<Option<(usize, FusionCache)>>,
    /// Set when the forward pass ran device-side, in which case the host fields
    /// above are empty and every activation lives in this cache instead. Shared
    /// rather than owned so that a `TransformerCache` stays `Clone`: device
    /// buffers cannot be duplicated by a derive.
    #[cfg(feature = "cuda")]
    device: Option<std::sync::Arc<crate::gpu_model::GpuCache>>,
}

/// One routed loop pass as the forward pass ran it.
#[derive(Clone, Debug)]
struct DepthPass {
    /// The hidden rows entering the pass.
    input: Matrix,
    /// `L_r(input)`, the loop blocks' output; read on `active` rows only.
    output: Matrix,
    /// The tokens that took this pass.
    active: Vec<bool>,
    /// `g` of every candidate, zero elsewhere.
    gates: Vec<f32>,
    /// `dL/dlogit` of the router from [`DepthPolicy::TopK`]'s cross-entropy.
    aux_grad: Vec<f32>,
    /// The batch quantile a training pass moves the threshold to.
    quantile: Option<f32>,
    /// `tau_r` under [`GateForm::AboveThreshold`], 0 otherwise: an active
    /// row's weight is `g - shift`.
    shift: f32,
    /// The real rows not active at this pass under [`ExitedRows::Visible`],
    /// whose frozen input fed every block's mixer; empty under `Hidden`.
    read_only: Vec<bool>,
    /// The entries of [`TransformerCache::blocks`] this pass ran, none when no
    /// token took it.
    blocks: std::ops::Range<usize>,
}

/// What [`TransformerLm::select_depth`] decided for one pass.
pub(crate) struct DepthSelection {
    pub(crate) active: Vec<bool>,
    pub(crate) aux_grad: Vec<f32>,
    pub(crate) aux_loss: f32,
    pub(crate) quantile: Option<f32>,
    /// `tau_r` under [`GateForm::AboveThreshold`] at passes 2 and up, else 0.
    pub(crate) shift: f32,
}

/// `hidden[t] += (gates[t] - shift) * output[t]` on the `active` rows.
pub(crate) fn gate_into(
    hidden: &mut Matrix,
    output: &Matrix,
    active: &[bool],
    gates: &[f32],
    shift: f32,
) {
    for (row, (&active, &gate)) in active.iter().zip(gates).enumerate() {
        if active {
            for (h, o) in hidden.row_mut(row).iter_mut().zip(output.row(row)) {
                *h += (gate - shift) * o;
            }
        }
    }
}

/// The real rows (`real`) that are not `active`: read only at a pass under
/// [`ExitedRows::Visible`]. Empty under `Hidden` or when there are none.
pub(crate) fn read_only_rows(
    exited: ExitedRows,
    real: impl Iterator<Item = bool>,
    active: &[bool],
) -> Vec<bool> {
    if exited == ExitedRows::Hidden {
        return Vec::new();
    }
    let rows: Vec<bool> = real.zip(active).map(|(real, &a)| real && !a).collect();
    if rows.contains(&true) {
        rows
    } else {
        Vec::new()
    }
}

/// `rows` of `from` added into `into`, and zeroed in `from`.
fn add_rows_into(into: &mut Matrix, from: &mut Matrix, rows: &[bool]) {
    let width = into.cols;
    for (row, _) in rows.iter().enumerate().filter(|(_, r)| **r) {
        let span = row * width..(row + 1) * width;
        for (a, b) in into.data[span.clone()].iter_mut().zip(&mut from.data[span]) {
            *a += *b;
            *b = 0.0;
        }
    }
}

/// `rows` of `from` copied over the same rows of `into`.
fn copy_rows(into: &mut Matrix, from: &Matrix, rows: &[bool]) {
    let width = into.cols;
    for (row, _) in rows.iter().enumerate().filter(|(_, r)| **r) {
        into.data[row * width..(row + 1) * width]
            .copy_from_slice(&from.data[row * width..(row + 1) * width]);
    }
}

/// The `level` quantile of `values` with linear interpolation, as
/// `torch.quantile`. `None` for no values.
fn quantile(values: &mut [f32], level: f32) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f32::total_cmp);
    let position = level.clamp(0.0, 1.0) * (values.len() - 1) as f32;
    let low = position.floor() as usize;
    let high = (low + 1).min(values.len() - 1);
    let fraction = position - low as f32;
    Some(values[low] + (values[high] - values[low]) * fraction)
}

impl TransformerCache {
    /// The tokens that took each loop pass, in pass order, under depth
    /// routing; empty otherwise.
    pub fn depth_active(&self) -> Vec<&[bool]> {
        #[cfg(feature = "cuda")]
        if let Some(device) = &self.device {
            return device.depth_active();
        }
        self.depth
            .iter()
            .map(|pass| pass.active.as_slice())
            .collect()
    }

    /// Summed load-balancing and z-losses from every MoE layer, already
    /// weighted.
    pub fn auxiliary_loss(&self) -> f32 {
        self.auxiliary_loss
    }

    /// The share of routed token slots each expert received, one vector per
    /// pass of a MoE layer in schedule order, so a looped layer logs each pass;
    /// each sums to one. Empty for a dense model.
    ///
    /// The benchmark's random tokens route almost evenly, real text need not:
    /// an expert well above `1 / num_experts` is the one every MoE cost
    /// estimate is waiting on.
    pub fn expert_loads(&self) -> Vec<Vec<f32>> {
        #[cfg(feature = "cuda")]
        if let Some(device) = &self.device {
            return device.expert_loads();
        }
        self.blocks
            .iter()
            .filter_map(TransformerBlockCache::expert_loads)
            .collect()
    }

    /// The batch this cache was produced from, which the loss needs in order
    /// to find the sequence boundaries.
    pub fn batch(&self) -> &TokenBatch {
        &self.batch
    }
}

/// Magic and version for the optimizer-state sidecar, so an unrelated or
/// outdated file is rejected instead of being read as moments. `RBOPT002`
/// tags each parameter with what it holds; `RBOPT001` (two moments for every
/// parameter, 0x0 for a frozen one) still loads.
const OPTIMIZER_STATE_MAGIC: &[u8; 8] = b"RBOPT002";
const OPTIMIZER_STATE_MAGIC_V1: &[u8; 8] = b"RBOPT001";
/// `RBOPT002` per-parameter tags: what follows the tag.
const STATE_NONE: u8 = 0;
const STATE_ADAM: u8 = 1;
const STATE_MUON: u8 = 2;
const WEIGHTS_MAGIC: &[u8; 8] = b"RBWTS001";
const LORA_MAGIC: &[u8; 8] = b"RBLOR001";

/// How [`TransformerLm::save_bin`] stores each weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Precision {
    /// Raw `f32`, 4 bytes per weight. Lossless, and the only choice that a
    /// training run can resume from without a visible jump in loss.
    F32,
    /// BF16, rounded to nearest even: 2 bytes per weight. Loads back as
    /// `f32` with 8 bits of mantissa, for inference and for shipping.
    /// [`TransformerLm::save_bin`] only; other loaders read it as `F32`.
    Bf16,
    /// Symmetric int8 with one `f32` scale per row: 1 byte per weight plus 4
    /// bytes per row. Lossy, for inference and for shipping a model.
    Q8,
    /// FP8 E4M3 with one `f32` scale per row, for the block linears of the
    /// FLUX-family transformer (`mmdit::Dit`) only: its modulations stay int8,
    /// its embeddings `f32`, and `ImagePipeline` loads the
    /// prompt encoder at [`Precision::Q8`]. Other loaders read it as `F32`
    /// and [`TransformerLm::save_bin`] refuses it. On a device without FP8
    /// tensor cores the bytes are widened to BF16 before each GEMM.
    Fp8,
}

/// The JSON preamble of a binary snapshot. Small: it holds no weights.
#[derive(Serialize, Deserialize)]
struct BinHeader {
    config: TransformerConfig,
    optimizer: Optimizer,
    optimizer_step: u64,
    precision: Precision,
    /// [`TransformerLm::depth_thresholds`] and the warm-up count. Absent
    /// before 6.1 and without depth routing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    depth_thresholds: Vec<f32>,
    #[serde(default)]
    depth_updates: u64,
}

/// Writes `data` as little-endian bytes through a 16 KiB scratch buffer, so a
/// checkpoint never holds a second full copy of its largest tensor.
fn write_f32s(writer: &mut impl Write, data: &[f32]) -> std::io::Result<()> {
    let mut bytes = Vec::with_capacity(4 * 4096);
    for chunk in data.chunks(4096) {
        bytes.clear();
        bytes.extend(chunk.iter().flat_map(|v| v.to_le_bytes()));
        writer.write_all(&bytes)?;
    }
    Ok(())
}

/// Rounds to the 255 levels int8 has, leaving -128 unused so the range stays
/// symmetric around zero.
fn quantize(value: f32, scale: f32) -> i8 {
    if scale == 0.0 {
        return 0;
    }
    (value / scale).round().clamp(-127.0, 127.0) as i8
}

/// A decoder-only language model.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransformerLm {
    pub config: TransformerConfig,
    pub embedding: Embedding,
    pub blocks: Vec<TransformerBlock>,
    pub final_norm: RmsNorm,
    /// `None` when embeddings are tied, in which case the embedding matrix is
    /// the output projection.
    pub lm_head: Option<Linear>,
    /// Present when `config.mtp` is. Absent in snapshots written before 6.0.
    #[serde(default)]
    pub mtp: Option<MtpHead>,
    /// The parameters of `config.features`, laid out by
    /// [`TransformerConfig::extra_shapes`].
    #[serde(default)]
    pub extras: Vec<Param>,
    /// One `[1, d_model]` router per loop pass when `config.mor` is set,
    /// [`TransformerConfig::depth_routers`] of them.
    #[serde(default)]
    pub depth_routers: Vec<Linear>,
    /// The gate threshold of each routed pass after the first, set by the
    /// running quantile during training.
    #[serde(default)]
    pub depth_thresholds: Vec<f32>,
    /// One per [`NgramMemoryConfig::fuse_before`] point, in order.
    #[serde(default)]
    pub memory_fusions: Vec<MemoryFusion>,
    /// Training micro-batches that moved the thresholds; the first
    /// [`THRESHOLD_WARMUP`] take the batch quantile as it is.
    #[serde(default)]
    depth_updates: usize,
    /// Only set inside accumulate_window_gradients. Forward records each
    /// window's statistic and backward leaves the shared snapshot untouched.
    #[serde(skip)]
    window_quantiles: Option<std::sync::OnceLock<Vec<f32>>>,
    /// Global counts for the active optimizer update. Never checkpoint transient loss units.
    #[serde(skip)]
    pub(crate) horizon_counts: Vec<usize>,
    /// Set by [`TransformerLm::set_depth_policy`]. Run state, not serialized.
    #[serde(skip)]
    depth_policy: DepthPolicy,
    pub optimizer: Optimizer,
    optimizer_step: usize,
    /// Set by [`TransformerLm::set_mtp_every`]. Run state, not serialized.
    #[serde(skip)]
    mtp_every: usize,
    /// Host training calls since the build, for `mtp_every`.
    #[serde(skip)]
    mtp_calls: usize,
    /// Set by [`TransformerLm::to_cuda`]. Never serialized: a snapshot is host
    /// data, and a restored model starts on the CPU.
    #[cfg(feature = "cuda")]
    #[serde(skip)]
    pub(crate) device: Option<std::sync::Arc<crate::gpu_transformer::GpuContext>>,
    /// Set by [`TransformerLm::to_xla`]: the weights, moments and gradients
    /// live on an XLA device, and the host parameters are stale until
    /// [`TransformerLm::sync_from_device`].
    #[cfg(feature = "xla")]
    #[serde(skip)]
    pub(crate) xla: Option<std::sync::Arc<std::sync::Mutex<crate::xla::lm::XlaLm>>>,
    /// Set by [`TransformerBuilder::mixed_precision`] and read by
    /// [`TransformerLm::to_cuda`]. Not serialized: it describes how to run a
    /// model, not what the model is, and a restored model starts on the CPU.
    #[serde(skip)]
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    mixed_precision: bool,
    /// Set by [`TransformerBuilder::z_loss`]. Not serialized, for the same
    /// reason as `mixed_precision`.
    #[serde(skip)]
    pub(crate) z_loss: f32,
    /// Set by [`TransformerBuilder::checkpoint`]: which blocks recompute
    /// their forward pass in the backward pass. Not serialized either.
    #[serde(skip)]
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) checkpoint: Vec<bool>,
    /// Set by [`TransformerLm::set_int8_decode`]. Not serialized either.
    #[serde(skip)]
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) int8_decode: bool,
    /// Set by [`TransformerLm::set_8bit_optimizer_state`]: whether
    /// [`TransformerLm::to_cuda`] uploads Adam moments as 8-bit. Not
    /// serialized either.
    #[cfg(feature = "cuda")]
    #[serde(skip)]
    eight_bit_state: bool,
}

/// Weights and configuration, not transient training or device state: two
/// models that predict identically are equal, wherever their buffers live.
impl PartialEq for TransformerLm {
    fn eq(&self, other: &Self) -> bool {
        self.config == other.config
            && self.embedding == other.embedding
            && self.blocks == other.blocks
            && self.final_norm == other.final_norm
            && self.lm_head == other.lm_head
            && self.mtp == other.mtp
            && self.extras == other.extras
            && self.depth_routers == other.depth_routers
            && self.depth_thresholds == other.depth_thresholds
            && self.memory_fusions == other.memory_fusions
            && self.optimizer == other.optimizer
    }
}

impl TransformerLm {
    pub fn builder() -> TransformerBuilder {
        TransformerBuilder::new()
    }

    fn from_builder(builder: TransformerBuilder) -> Result<Self, NetworkError> {
        let config = builder.config;
        config.validate()?;

        let mut rng = builder
            .seed
            .map_or_else(StdRng::from_entropy, StdRng::seed_from_u64);
        let rope = Rope::scaled(
            config.head_dim,
            config.max_seq_len,
            config.rope_base,
            config.rope_scaling,
        )?;

        let embedding = Embedding::new(config.vocab_size, config.d_model, &mut rng);
        let mut blocks = Vec::with_capacity(config.n_layers);

        for layer in 0..config.n_layers {
            let feed_forward = if config.is_moe_layer(layer) {
                FeedForward::moe(config.d_model, config.moe_config_for(layer), &mut rng)?
            } else {
                FeedForward::swiglu(config.d_model, config.d_ff, &mut rng)
            };

            if let (MixerKind::Mla, Some(mla)) = (config.mixer(layer), &config.mla) {
                let mut mla = Mla::new(
                    mla,
                    config.d_model,
                    config.max_seq_len,
                    config.rope_base,
                    &mut rng,
                )?;
                mla.latent_norm.eps = config.rmsnorm_eps;
                blocks.push(TransformerBlock::with_mixer(
                    Mixer::Mla(mla),
                    feed_forward,
                    config.rmsnorm_eps,
                ));
                continue;
            }
            blocks.push(TransformerBlock::new(
                config.d_model,
                config.n_heads,
                config.n_kv_heads,
                config.head_dim,
                rope.clone(),
                feed_forward,
                config.rmsnorm_eps,
                &mut rng,
            )?);
            if let (Some(MixerKind::GatedDelta), Some(gated_delta)) =
                (config.mixers.get(layer), &config.gated_delta)
            {
                blocks.last_mut().expect("a block was just pushed").mixer =
                    Mixer::GatedDelta(GatedDeltaNet::new(gated_delta, config.d_model, &mut rng));
            }
            if !config.causal {
                // Set after construction rather than threaded through a
                // ninth argument: the block owns the attention and nothing
                // else in it changes.
                blocks
                    .last_mut()
                    .expect("a block was just pushed")
                    .attention_mut()
                    .set_causal(false);
            }
            if let Mixer::Attention(attention) =
                &mut blocks.last_mut().expect("a block was just pushed").mixer
            {
                attention.set_window(config.attention_window);
            }
        }

        let lm_head = (!config.tie_embeddings)
            .then(|| Linear::new(config.d_model, config.vocab_size, &mut rng));
        // Drawn last, so a model without a head is the model it always was.
        let mtp = match &config.mtp {
            Some(mtp) => Some(MtpHead::new(&config, mtp, &mut rng)?),
            None => None,
        };

        let mut extras = vec![];
        let shapes = config.extra_shapes();
        let first_table =
            shapes.len() - config.features.ngram.as_ref().map_or(0, |n| n.orders.len());
        for (i, [rows, cols]) in shapes.into_iter().enumerate() {
            extras.push(match (rows, cols) {
                // Value mix.
                (1, 1) => Param::filled(1, 1, 0.5),
                // Query and key gains.
                (1, _) => Param::filled(1, cols, 1.0),
                // N-gram tables start silent.
                _ if i >= first_table => Param::zeros(rows, cols),
                // Gates.
                _ => {
                    let mut gate = Param::he_uniform(rows, cols, cols, &mut rng);
                    gate.hidden_matrix = true;
                    gate
                }
            });
        }

        // Drawn last, so a model without routing builds the weights it did.
        let depth_routers = (0..config.depth_routers())
            .map(|_| {
                let weight = (0..config.d_model)
                    .map(|_| crate::gated_delta::normal(&mut rng, 0.02))
                    .collect();
                Linear {
                    weight: Param::new(Matrix::from_vec(1, config.d_model, weight)),
                    lora: None,
                }
            })
            .collect();
        let depth_thresholds = vec![0.0; config.depth_routers().saturating_sub(1)];
        // After the routers, for the same reason.
        let memory_fusions = config
            .ngram_memory
            .as_ref()
            .map_or_else(Vec::new, |memory| {
                memory
                    .fuse_before
                    .iter()
                    .map(|_| {
                        MemoryFusion::new(
                            config.d_model,
                            memory.token_width(),
                            config.rmsnorm_eps,
                            &mut rng,
                        )
                    })
                    .collect()
            });

        let mut model = Self {
            final_norm: RmsNorm::new(config.d_model, config.rmsnorm_eps),
            config,
            extras,
            depth_routers,
            depth_thresholds,
            memory_fusions,
            depth_updates: 0,
            window_quantiles: None,
            horizon_counts: Vec::new(),
            depth_policy: DepthPolicy::default(),
            embedding,
            blocks,
            lm_head,
            mtp,
            optimizer: builder.optimizer,
            optimizer_step: 0,
            mtp_every: 0,
            mtp_calls: 0,
            #[cfg(feature = "cuda")]
            device: None,
            #[cfg(feature = "xla")]
            xla: None,
            mixed_precision: builder.mixed_precision,
            z_loss: builder.z_loss,
            checkpoint: builder.checkpoint,
            int8_decode: false,
            #[cfg(feature = "cuda")]
            eight_bit_state: false,
        };
        if let Some(lora) = model.config.lora {
            model.attach_lora(lora);
        }
        model.mark_hidden_matrices();
        Ok(model)
    }

    /// Flags the weights [`Optimizer::Muon`] orthogonalizes: every mixer and
    /// feed-forward projection, experts included. The embedding, the LM head,
    /// the MoE routers, norm gains and LoRA adapters stay on AdamW. New mixers
    /// list their hidden matrices here.
    fn mark_hidden_matrices(&mut self) {
        for block in &mut self.blocks {
            for linear in block.linears_mut() {
                linear.weight.hidden_matrix = true;
            }
            if let FeedForward::Moe(moe) = &mut block.feed_forward {
                for router in moe.router.linears_mut() {
                    router.weight.hidden_matrix = false;
                }
            }
            // One row per head: gates, not hidden matrices, so they stay on AdamW.
            if let Mixer::GatedDelta(layer) = &mut block.mixer {
                layer.decay.weight.hidden_matrix = false;
                layer.write.weight.hidden_matrix = false;
            }
        }
        if let Some(head) = &mut self.mtp {
            for linear in head.linears_mut() {
                linear.weight.hidden_matrix = true;
            }
        }
    }

    /// Counts taken from the built modules. Agrees with
    /// [`TransformerConfig::parameter_counts`].
    pub fn parameter_counts(&self) -> ParameterCounts {
        let head = self.lm_head.as_ref().map_or(0, |head| head.weight.len());
        let mtp = self.mtp.as_ref().map_or(0, MtpHead::num_parameters);
        let (extra_total, extra_active) = self.config.extra_counts();
        let routers: usize = self
            .depth_routers
            .iter()
            .map(|router| router.weight.len())
            .sum::<usize>()
            + self
                .memory_fusions
                .iter()
                .map(MemoryFusion::num_parameters)
                .sum::<usize>();
        let base =
            self.embedding.weight.len() + self.final_norm.weight.len() + head + mtp + routers;

        ParameterCounts {
            total: base
                + extra_total
                + self
                    .blocks
                    .iter()
                    .map(TransformerBlock::num_parameters)
                    .sum::<usize>(),
            active: base
                + extra_active
                + self
                    .blocks
                    .iter()
                    .map(TransformerBlock::active_parameters)
                    .sum::<usize>(),
        }
    }

    /// One empty decoding state per pass of [`TransformerConfig::schedule`]:
    /// for attention, a key/value cache sized for `max_seq_len`. A looped
    /// block reads different rows on each pass, so each pass keeps its own.
    pub fn new_mixer_states(&self) -> Vec<MixerState> {
        self.config
            .schedule()
            .into_iter()
            .map(|index| self.mixer_state(&self.blocks[index].mixer))
            .collect()
    }

    pub(crate) fn mixer_state(&self, mixer: &Mixer) -> MixerState {
        match mixer {
            Mixer::Mla(mla) => MixerState::Mla(mla.new_cache()),
            Mixer::GatedDelta(layer) => MixerState::GatedDelta(layer.new_state()),
            _ => MixerState::Attention(KvCache::with_capacity(
                self.config.n_kv_heads,
                self.config.head_dim,
                self.config.max_seq_len,
            )),
        }
    }

    /// Forward pass over a batch of sequences, returning
    /// `[batch * seq_len, vocab_size]` logits.
    ///
    /// Sequences are packed into one matrix, so every matmul in the model is
    /// `batch` times taller than it would be for a single sequence. Short
    /// sequences are right-padded; their rows produce logits that the loss
    /// ignores.
    pub fn forward_train<S: AsRef<[u32]>>(
        &self,
        sequences: &[S],
    ) -> Result<(Matrix, TransformerCache), NetworkError> {
        self.forward_batch(&TokenBatch::new(sequences)?)
    }

    /// [`TransformerLm::forward_train`] over an already-packed batch.
    ///
    /// Under depth routing this is a training pass: the backward pass after
    /// it moves the thresholds, and for the first 100
    /// batches the batch quantile selects the tokens. [`evaluate`](Self::evaluate)
    /// and [`log_probabilities`](Self::log_probabilities) select by the
    /// thresholds alone, as decoding does.
    pub fn forward_batch(
        &self,
        batch: &TokenBatch,
    ) -> Result<(Matrix, TransformerCache), NetworkError> {
        self.forward_batch_with(batch, true)
    }

    /// [`TransformerLm::forward_batch`] for a model with an n-gram memory:
    /// `memory` is what [`NgramMemory::gather`](crate::ngram_memory::NgramMemory::gather)
    /// returned for the batch's rows, `[batch * seq_len, token_width]`.
    /// [`TransformerLm::backward_memory`] returns its gradient.
    pub fn forward_batch_memory(
        &self,
        batch: &TokenBatch,
        memory: &Matrix,
    ) -> Result<(Matrix, TransformerCache), NetworkError> {
        self.forward_batch_inner(batch, true, Some(memory))
    }

    /// Validation never applies training-time routing or the teacher-forced head.
    pub fn validation_lm(&self, batch: &TokenBatch, memory: &Matrix) -> Result<f32, NetworkError> {
        let (logits, _) = self.forward_batch_inner(batch, false, Some(memory))?;
        Ok(causal_lm_loss_batch(&logits, batch)?.loss)
    }

    fn forward_batch_with(
        &self,
        batch: &TokenBatch,
        training: bool,
    ) -> Result<(Matrix, TransformerCache), NetworkError> {
        self.forward_batch_inner(batch, training, None)
    }

    /// [`TransformerLm::forward_train`] for the next chunk of each of
    /// `sequences`' streams: `carry[s]` holds stream `s`'s mixer states after
    /// its earlier chunks, one per pass of [`TransformerConfig::schedule`]
    /// as [`TransformerLm::new_mixer_states`] makes them (fresh ones for a
    /// stream's first chunk). Returns the states after this chunk with the
    /// usual logits and cache.
    ///
    /// The carry is a constant: [`TransformerLm::backward`] sends no gradient
    /// into it, and `carry` itself is left as it was. The states are plain
    /// host memory, so parking a stream is keeping (or cloning) its
    /// `Vec<MixerState>` until its next chunk.
    pub fn forward_train_carried<S: AsRef<[u32]>>(
        &self,
        sequences: &[S],
        carry: &[Vec<MixerState>],
    ) -> Result<(Matrix, TransformerCache, Vec<Vec<MixerState>>), NetworkError> {
        self.forward_batch_carried(&TokenBatch::new(sequences)?, carry, None)
    }

    /// [`TransformerLm::forward_train_carried`] over a packed batch, with
    /// the n-gram memory rows of a memory model (see
    /// [`NgramMemory::rows_for_batch_carried`](crate::ngram_memory::NgramMemory::rows_for_batch_carried)).
    /// A training pass, as [`TransformerLm::forward_batch`] is.
    pub fn forward_batch_carried(
        &self,
        batch: &TokenBatch,
        carry: &[Vec<MixerState>],
        memory: Option<&Matrix>,
    ) -> Result<(Matrix, TransformerCache, Vec<Vec<MixerState>>), NetworkError> {
        self.forward_carried(batch, true, memory, carry)
    }

    fn forward_carried(
        &self,
        batch: &TokenBatch,
        training: bool,
        memory: Option<&Matrix>,
        carry: &[Vec<MixerState>],
    ) -> Result<(Matrix, TransformerCache, Vec<Vec<MixerState>>), NetworkError> {
        self.check_carry(batch, carry)?;
        let (logits, cache, states) =
            self.forward_batch_core(batch, training, memory, Some(carry.to_vec()))?;
        Ok((logits, cache, states.unwrap_or_default()))
    }

    /// Refuses a carry that does not fit `batch`, or a backend without one.
    fn check_carry(
        &self,
        batch: &TokenBatch,
        carry: &[Vec<MixerState>],
    ) -> Result<(), NetworkError> {
        #[cfg(feature = "xla")]
        if self.xla.is_some() {
            self.check_not_on_device("run carried-state chunks")?;
        }
        let passes = self.config.schedule().len();
        if carry.len() != batch.batch() || carry.iter().any(|states| states.len() != passes) {
            return Err(NetworkError::InvalidConfig(format!(
                "a carried chunk needs {} streams of {passes} mixer states (new_mixer_states)",
                batch.batch()
            )));
        }
        let already = carry
            .iter()
            .filter_map(|states| states.first().map(MixerState::len))
            .max()
            .unwrap_or(0);
        self.check_length(batch.seq_len(), already)
    }

    /// Block `index` as pass `pass`, its feed-forward over the rows
    /// `ffn_layout` marks (see [`TransformerBlock::forward_train_with`]);
    /// with a carry, each sequence reads and advances its state `state` of
    /// the schedule.
    #[allow(clippy::too_many_arguments)]
    fn run_block(
        &self,
        index: usize,
        input: &Matrix,
        layout: crate::batch::Layout<'_>,
        ffn_layout: crate::batch::Layout<'_>,
        pass: usize,
        carry: Option<&mut Vec<Vec<MixerState>>>,
        state: usize,
    ) -> Result<(Matrix, TransformerBlockCache), NetworkError> {
        let block = &self.blocks[index];
        match carry {
            None => block.forward_train_with(input, layout, ffn_layout, pass, None),
            Some(carry) => {
                let mut states: Vec<&mut MixerState> =
                    carry.iter_mut().map(|states| &mut states[state]).collect();
                block.forward_train_with(input, layout, ffn_layout, pass, Some(&mut states))
            }
        }
    }

    /// Refuses an n-gram memory this model was not built for: another
    /// shape, seed (and so other hash constants) or vocabulary. A file's
    /// primes and multipliers are checked against its own config when it is
    /// opened, so agreeing on the config and vocabulary is agreeing on all.
    /// Call it after loading a model and its memory file to resume or serve.
    pub fn check_ngram_memory(
        &self,
        memory: &crate::ngram_memory::NgramMemory,
    ) -> Result<(), NetworkError> {
        if self.config.ngram_memory.as_ref() != Some(memory.config())
            || memory.vocab_size() != self.config.vocab_size
        {
            return Err(NetworkError::InvalidConfig(format!(
                "the n-gram memory ({:?}, vocabulary {}) is not this model's ({:?}, vocabulary {})",
                memory.config(),
                memory.vocab_size(),
                self.config.ngram_memory,
                self.config.vocab_size
            )));
        }
        Ok(())
    }

    /// Refuses a forward pass without the memory a model has, with one it
    /// has not, or with the wrong shape.
    pub(crate) fn check_memory(
        &self,
        rows: usize,
        memory: Option<&Matrix>,
    ) -> Result<(), NetworkError> {
        match (&self.config.ngram_memory, memory) {
            (None, None) => Ok(()),
            (Some(config), Some(memory))
                if (memory.rows, memory.cols) == (rows, config.token_width()) =>
            {
                Ok(())
            }
            (Some(config), Some(memory)) => Err(NetworkError::InvalidConfig(format!(
                "the n-gram memory rows are [{}, {}], the batch needs [{rows}, {}]",
                memory.rows,
                memory.cols,
                config.token_width()
            ))),
            (Some(_), None) => Err(NetworkError::InvalidConfig(
                "this model has an n-gram memory: run it through the *_memory methods".into(),
            )),
            (None, Some(_)) => Err(NetworkError::InvalidConfig(
                "this model has no n-gram memory to read".into(),
            )),
        }
    }

    /// Fuses `memory` into `hidden` when a fusion point sits before `block`.
    pub(crate) fn fuse(
        &self,
        block: usize,
        hidden: Matrix,
        memory: Option<&Matrix>,
    ) -> (Matrix, Option<(usize, FusionCache)>) {
        let point = self.config.ngram_memory.as_ref().and_then(|config| {
            config
                .fuse_before
                .iter()
                .position(|&before| before == block)
        });
        match (point, memory) {
            (Some(point), Some(memory)) => {
                let (fused, cache) = self.memory_fusions[point].forward(&hidden, memory);
                (fused, Some((point, cache)))
            }
            _ => (hidden, None),
        }
    }

    fn forward_batch_inner(
        &self,
        batch: &TokenBatch,
        training: bool,
        memory: Option<&Matrix>,
    ) -> Result<(Matrix, TransformerCache), NetworkError> {
        self.check_length(batch.seq_len(), 0)?;
        let (logits, cache, _) = self.forward_batch_core(batch, training, memory, None)?;
        Ok((logits, cache))
    }

    /// The forward pass, each sequence continuing from `carry` when given
    /// (see [`forward_carried`](Self::forward_carried)), which comes back
    /// advanced over the batch.
    #[allow(clippy::type_complexity)]
    fn forward_batch_core(
        &self,
        batch: &TokenBatch,
        training: bool,
        memory: Option<&Matrix>,
        mut carry: Option<Vec<Vec<MixerState>>>,
    ) -> Result<(Matrix, TransformerCache, Option<Vec<Vec<MixerState>>>), NetworkError> {
        self.check_memory(batch.rows(), memory)?;

        #[cfg(feature = "cuda")]
        if let Some(context) = &self.device {
            let (logits, cache) = crate::gpu_model::forward(
                self,
                context,
                batch,
                memory,
                training,
                carry.as_deref_mut(),
            )?;
            self.check_device()?;
            return Ok((
                logits,
                TransformerCache {
                    batch: batch.clone(),
                    blocks: Vec::new(),
                    schedule: Vec::new(),
                    final_input: Matrix::new(0, 0),
                    final_output: Matrix::new(0, 0),
                    auxiliary_loss: cache.auxiliary_loss(),
                    depth: Vec::new(),
                    depth_training: false,
                    fused: Vec::new(),
                    device: Some(std::sync::Arc::new(cache)),
                },
                carry,
            ));
        }

        let layout = batch.layout();
        // Each sequence's absolute first position, which depth routing reads.
        let offsets: Vec<usize> = match &carry {
            Some(carry) => carry
                .iter()
                .map(|states| states.first().map_or(0, MixerState::len))
                .collect(),
            None => vec![0; batch.batch()],
        };
        let mut hidden = self.embedding.forward(batch.ids())?;
        let mut schedule = self.config.schedule();
        let mut blocks = Vec::with_capacity(schedule.len());
        let mut fused = Vec::with_capacity(schedule.len());
        let mut depth = Vec::new();
        let mut depth_loss = 0.0;

        match (&self.config.mor, self.config.looping) {
            (Some(mor), Some(looping)) => {
                let loop_end = looping.start + looping.len;
                for index in 0..looping.start {
                    let (input, fusion) = self.fuse(index, hidden, memory);
                    let (output, cache) =
                        self.run_block(index, &input, layout, layout, 0, carry.as_mut(), index)?;
                    blocks.push(cache);
                    fused.push(fusion);
                    hidden = output;
                }
                schedule = (0..looping.start).collect();
                let mut candidates: Vec<bool> =
                    (0..hidden.rows).map(|row| layout.is_valid(row)).collect();
                for pass in 0..looping.count {
                    let logits = self.depth_routers[pass].forward(&hidden).data;
                    let gates: Vec<f32> = logits
                        .iter()
                        .zip(&candidates)
                        .map(|(&logit, &candidate)| {
                            if candidate {
                                mor.alpha * sigmoid(logit)
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    let seq_len = batch.seq_len();
                    let positions: Vec<usize> = (0..hidden.rows)
                        .map(|row| offsets[row / seq_len] + row % seq_len)
                        .collect();
                    let selection = self.select_depth(
                        pass,
                        &candidates,
                        &gates,
                        &logits,
                        &positions,
                        seq_len,
                        training,
                    )?;
                    depth_loss += selection.aux_loss;
                    let start = blocks.len();
                    let first_state = looping.start + pass * looping.len;
                    let read_only = read_only_rows(
                        mor.exited,
                        (0..hidden.rows).map(|row| layout.is_valid(row)),
                        &selection.active,
                    );
                    let output = if selection.active.contains(&true) {
                        let (output, caches, fusions) = self.loop_pass(
                            &hidden,
                            seq_len,
                            &selection.active,
                            &read_only,
                            pass,
                            memory,
                            carry.as_mut().map(|carry| (carry, first_state)),
                        )?;
                        blocks.extend(caches);
                        fused.extend(fusions);
                        schedule.extend(looping.start..loop_end);
                        output
                    } else {
                        // No token takes the pass. Read-only rows still write
                        // into a carried state, from their frozen stream; with
                        // none, the states skip the chunk.
                        if let Some(carry) = carry.as_mut() {
                            for (offset, index) in (looping.start..loop_end).enumerate() {
                                let state = first_state + offset;
                                if read_only.is_empty() {
                                    carry
                                        .iter_mut()
                                        .for_each(|states| states[state].skip(seq_len));
                                } else {
                                    let mut states: Vec<&mut MixerState> =
                                        carry.iter_mut().map(|states| &mut states[state]).collect();
                                    self.blocks[index].write_carried(
                                        &hidden,
                                        layout,
                                        &mut states,
                                    )?;
                                }
                            }
                        }
                        Matrix::new(hidden.rows, hidden.cols)
                    };
                    // The shared stack already contains block residuals.
                    let next = if pass == 0 && self.config.direct_first() {
                        output.clone()
                    } else {
                        let mut next = hidden.clone();
                        gate_into(
                            &mut next,
                            &output,
                            &selection.active,
                            &gates,
                            selection.shift,
                        );
                        next
                    };
                    depth.push(DepthPass {
                        input: hidden,
                        output,
                        active: selection.active.clone(),
                        gates,
                        aux_grad: selection.aux_grad,
                        quantile: selection.quantile,
                        shift: selection.shift,
                        read_only,
                        blocks: start..blocks.len(),
                    });
                    hidden = next;
                    candidates = selection.active;
                }
                for index in loop_end..self.config.n_layers {
                    let (input, fusion) = self.fuse(index, hidden, memory);
                    let state = index + (looping.count - 1) * looping.len;
                    let (output, cache) =
                        self.run_block(index, &input, layout, layout, 0, carry.as_mut(), state)?;
                    blocks.push(cache);
                    fused.push(fusion);
                    schedule.push(index);
                    hidden = output;
                }
            }
            _ => {
                for (state, (&index, pass)) in schedule
                    .iter()
                    .zip(self.config.schedule_passes())
                    .enumerate()
                {
                    // A point at the loop entry fuses at every pass.
                    let (input, fusion) = self.fuse(index, hidden, memory);
                    let (output, cache) =
                        self.run_block(index, &input, layout, layout, pass, carry.as_mut(), state)?;
                    blocks.push(cache);
                    fused.push(fusion);
                    hidden = output;
                }
            }
        }
        self.pool_moe_passes(&schedule, &mut blocks);
        let auxiliary_loss = blocks
            .iter()
            .map(TransformerBlockCache::auxiliary_loss)
            .sum::<f32>()
            + depth_loss;

        let final_output = self.final_norm.forward(&hidden);
        let logits = self.head_forward(&final_output);

        self.check_device()?;

        Ok((
            logits,
            TransformerCache {
                batch: batch.clone(),
                blocks,
                schedule,
                final_input: hidden,
                final_output,
                auxiliary_loss,
                depth_training: training && !depth.is_empty(),
                depth,
                fused,
                #[cfg(feature = "cuda")]
                device: None,
            },
            carry,
        ))
    }

    /// The loop blocks once over `hidden`, as plain blocks of pass `pass`,
    /// with the `active` rows as tokens. The `read_only` rows (none under
    /// [`ExitedRows::Hidden`]) feed every block's mixer their row of
    /// `hidden` as keys, values and state writes, and take no fusion and no
    /// feed-forward; the other rows are not seen at all. Only the active
    /// output rows are to be read. A fusion point at the loop entry is part
    /// of the pass, so the gate scales it too. With a carry, the pass reads
    /// and advances its states from state `.1` of the schedule on.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn loop_pass(
        &self,
        hidden: &Matrix,
        seq_len: usize,
        active: &[bool],
        read_only: &[bool],
        pass: usize,
        memory: Option<&Matrix>,
        mut carry: Option<(&mut Vec<Vec<MixerState>>, usize)>,
    ) -> Result<
        (
            Matrix,
            Vec<TransformerBlockCache>,
            Vec<Option<(usize, FusionCache)>>,
        ),
        NetworkError,
    > {
        let looping = self.config.looping.expect("depth routing needs a loop");
        let ffn_layout = crate::batch::Layout {
            seq_len: Some(seq_len),
            valid: Some(active),
        };
        let seen: Vec<bool> = if read_only.is_empty() {
            Vec::new()
        } else {
            active
                .iter()
                .zip(read_only)
                .map(|(&a, &r)| a || r)
                .collect()
        };
        let layout = crate::batch::Layout {
            seq_len: Some(seq_len),
            valid: Some(if seen.is_empty() { active } else { &seen }),
        };
        let mut output = hidden.clone();
        let mut caches = Vec::with_capacity(looping.len);
        let mut fused = Vec::with_capacity(looping.len);
        for index in looping.start..looping.start + looping.len {
            let (mut input, fusion) = self.fuse(index, output, memory);
            copy_rows(&mut input, hidden, read_only);
            let (next, cache) = match &mut carry {
                Some((carry, first)) => {
                    let state = *first + index - looping.start;
                    let carry = Some(&mut **carry);
                    self.run_block(index, &input, layout, ffn_layout, pass, carry, state)?
                }
                None => {
                    self.blocks[index].forward_train_with(&input, layout, ffn_layout, pass, None)?
                }
            };
            caches.push(cache);
            fused.push(fusion);
            output = next;
        }
        Ok((output, caches, fused))
    }

    /// Which `candidates` take loop pass `pass` under the depth policy, from
    /// their gates, router logits and positions in their sequences. Only a
    /// training batch (`training`) takes the batch quantile or the top share.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_depth(
        &self,
        pass: usize,
        candidates: &[bool],
        gates: &[f32],
        logits: &[f32],
        positions: &[usize],
        seq_len: usize,
        training: bool,
    ) -> Result<DepthSelection, NetworkError> {
        let mor = self.config.mor.as_ref().expect("depth routing");
        let rows = candidates.len();
        let mut selection = DepthSelection {
            active: candidates.to_vec(),
            aux_grad: vec![0.0; rows],
            aux_loss: 0.0,
            quantile: None,
            shift: 0.0,
        };
        if pass == 0 {
            return Ok(selection);
        }
        let share = mor.shares[pass - 1];
        let shifted = mor.gate == GateForm::AboveThreshold;
        if shifted && matches!(self.depth_policy, DepthPolicy::TopK) {
            // Top-k picks by rank, so the weight is zero at the stored
            // threshold, the one the model is served with.
            selection.shift = self.depth_thresholds[pass - 1];
        }
        match self.depth_policy {
            DepthPolicy::Fixed(depth) => {
                if pass >= depth {
                    selection.active.fill(false);
                }
            }
            DepthPolicy::Random(seed) => {
                use rand::Rng;
                for (row, active) in selection.active.iter_mut().enumerate() {
                    let key = seed ^ ((pass as u64) << 48) ^ positions[row] as u64;
                    *active &= StdRng::seed_from_u64(key).r#gen::<f32>() < share;
                }
            }
            DepthPolicy::TopK => {
                if !training {
                    return Err(NetworkError::InvalidConfig(
                        "DepthPolicy::TopK selects within a training batch; inference needs \
                         Threshold, Fixed or Random"
                            .into(),
                    ));
                }
                let count = candidates.iter().filter(|&&c| c).count().max(1) as f32;
                let starts: Vec<usize> = (0..rows).step_by(seq_len.max(1)).collect();
                for (index, &start) in starts.iter().enumerate() {
                    let end = starts.get(index + 1).copied().unwrap_or(rows);
                    let mut ranked: Vec<usize> =
                        (start..end).filter(|&row| candidates[row]).collect();
                    let take = (share * ranked.len() as f32).ceil() as usize;
                    ranked.sort_by(|&a, &b| gates[b].total_cmp(&gates[a]));
                    for (rank, &row) in ranked.iter().enumerate() {
                        let target = if rank < take { 1.0 } else { 0.0 };
                        selection.active[row] = rank < take;
                        let probability = sigmoid(logits[row]);
                        selection.aux_loss -= mor.aux_weight / count
                            * (target * probability.max(1e-12).ln()
                                + (1.0 - target) * (1.0 - probability).max(1e-12).ln());
                        selection.aux_grad[row] = mor.aux_weight / count * (probability - target);
                    }
                }
            }
            DepthPolicy::Threshold => {
                let mut threshold = self.depth_thresholds[pass - 1];
                if training && let Some(record) = &self.window_quantiles {
                    let mut quantiles = Vec::new();
                    for (window, active) in selection.active.chunks_mut(seq_len).enumerate() {
                        let start = window * seq_len;
                        let values = &gates[start..start + active.len()];
                        let mut scores: Vec<_> = values
                            .iter()
                            .zip(active.iter())
                            .filter_map(|(&value, &valid)| valid.then_some(value))
                            .collect();
                        let q = quantile(&mut scores, 1.0 - share).ok_or_else(|| {
                            NetworkError::InvalidConfig("empty routing window".into())
                        })?;
                        quantiles.push(q);
                        let cutoff = if self.depth_updates < THRESHOLD_WARMUP {
                            q
                        } else {
                            threshold
                        };
                        for (row, &gate) in active.iter_mut().zip(values) {
                            *row &= gate > cutoff;
                        }
                    }
                    record.set(quantiles).map_err(|_| {
                        NetworkError::InvalidConfig("more than one optional routing pass".into())
                    })?;
                    return Ok(selection);
                }
                if training {
                    let mut scores: Vec<f32> = (0..rows)
                        .filter(|&row| candidates[row])
                        .map(|row| gates[row])
                        .collect();
                    selection.quantile = quantile(&mut scores, 1.0 - share);
                    if self.depth_updates < THRESHOLD_WARMUP
                        && let Some(quantile) = selection.quantile
                    {
                        threshold = quantile;
                    }
                }
                for (active, &gate) in selection.active.iter_mut().zip(gates) {
                    *active &= gate > threshold;
                }
                if shifted {
                    selection.shift = threshold;
                }
            }
        }
        Ok(selection)
    }

    /// Pools each looped MoE block's load over its passes in this
    /// micro-batch; see [`MoeLayer::pool_passes`](crate::moe::MoeLayer::pool_passes).
    fn pool_moe_passes(&self, schedule: &[usize], blocks: &mut [TransformerBlockCache]) {
        let Some(looping) = self.config.looping else {
            return;
        };
        for (offset, block) in self.blocks[looping.start..looping.start + looping.len]
            .iter()
            .enumerate()
        {
            let index = looping.start + offset;
            let FeedForward::Moe(moe) = &block.feed_forward else {
                continue;
            };
            let mut caches: Vec<_> = schedule
                .iter()
                .zip(blocks.iter_mut())
                .filter(|&(&block, _)| block == index)
                .filter_map(|(_, cache)| cache.moe_cache_mut())
                .collect();
            moe.pool_passes(&mut caches);
        }
    }

    /// Inference-only forward pass, appending to the caches.
    ///
    /// Pass the whole prompt with empty caches to prefill, then one token at a
    /// time; the caches carry the position, so the caller does not track it.
    pub fn forward_cached(
        &self,
        ids: &[u32],
        caches: &mut [MixerState],
    ) -> Result<Matrix, NetworkError> {
        Ok(self.forward_cached_hidden(ids, caches)?.0)
    }

    /// [`forward_cached`](Self::forward_cached) for a model with an n-gram
    /// memory: `memory` holds the rows `ids` read, gathered from
    /// [`NgramMemory::rows_for`](crate::ngram_memory::NgramMemory::rows_for)
    /// with the sequence's earlier tokens as the carry.
    pub fn forward_cached_memory(
        &self,
        ids: &[u32],
        caches: &mut [MixerState],
        memory: &Matrix,
    ) -> Result<Matrix, NetworkError> {
        Ok(self
            .forward_cached_inner(ids, caches, Some(memory), None)?
            .0)
    }

    /// [`forward_cached`](Self::forward_cached), also returning the hidden
    /// rows before the final norm, which an MTP head reads.
    fn forward_cached_hidden(
        &self,
        ids: &[u32],
        caches: &mut [MixerState],
    ) -> Result<(Matrix, Matrix), NetworkError> {
        self.forward_cached_inner(ids, caches, None, None)
    }

    /// The cached forward pass; under depth routing `depths[d]` counts each
    /// token that stopped after `d + 1` passes.
    fn forward_cached_inner(
        &self,
        ids: &[u32],
        caches: &mut [MixerState],
        memory: Option<&Matrix>,
        depths: Option<&mut [usize]>,
    ) -> Result<(Matrix, Matrix), NetworkError> {
        self.check_memory(ids.len(), memory)?;
        let schedule = self.config.schedule();
        if caches.len() != schedule.len() {
            return Err(NetworkError::InvalidConfig(format!(
                "expected one kv cache per block pass ({}), got {}",
                schedule.len(),
                caches.len()
            )));
        }
        self.check_length(ids.len(), caches.first().map_or(0, MixerState::len))?;

        let mut hidden = self.embedding.forward(ids)?;
        match (&self.config.mor, self.config.looping) {
            (Some(_), Some(looping)) => {
                hidden = self.routed_cached(hidden, caches, looping, memory, depths)?;
            }
            _ => {
                let passes = self.config.schedule_passes();
                for ((&index, cache), pass) in schedule.iter().zip(caches.iter_mut()).zip(passes) {
                    let input = self.fuse(index, hidden, memory).0;
                    hidden = self.cached_block(index, &input, cache, pass)?;
                }
            }
        }

        let logits = self.head_forward(&self.final_norm.forward(&hidden));
        self.check_device()?;
        Ok((logits, hidden))
    }

    /// Which of the `candidates` rows of `hidden` take loop pass `pass` when
    /// decoding, every row's gate (zero off the candidates) and the shift
    /// of [`DepthSelection`].
    pub(crate) fn route_pass(
        &self,
        pass: usize,
        hidden: &Matrix,
        candidates: &[bool],
        positions: &[usize],
    ) -> Result<(Vec<bool>, Vec<f32>, f32), NetworkError> {
        let alpha = self.config.mor.as_ref().expect("depth routing").alpha;
        let logits = self.depth_routers[pass].forward(hidden).data;
        let gates: Vec<f32> = logits
            .iter()
            .zip(candidates)
            .map(|(&logit, &candidate)| {
                if candidate {
                    alpha * sigmoid(logit)
                } else {
                    0.0
                }
            })
            .collect();
        let rows = positions.len();
        let selection =
            self.select_depth(pass, candidates, &gates, &logits, positions, rows, false)?;
        Ok((selection.active, gates, selection.shift))
    }

    /// Block `index` over `input` against its cache.
    fn cached_block(
        &self,
        index: usize,
        input: &Matrix,
        cache: &mut MixerState,
        pass: usize,
    ) -> Result<Matrix, NetworkError> {
        #[cfg(test)]
        BLOCK_ROWS.set(BLOCK_ROWS.get() + input.rows);
        self.blocks[index].forward_cached(input, cache, pass)
    }

    /// [`forward_cached_hidden`](Self::forward_cached_hidden)'s blocks under
    /// depth routing. Each token's depth comes from its own gates against the
    /// thresholds, so decoding a token alone picks what the batch pass picks
    /// for it. A token that skips a pass runs none of its blocks; under
    /// [`ExitedRows::Visible`] it writes its frozen stream into each loop
    /// block's state, under `Hidden` it leaves the states without an entry,
    /// only one position further on.
    fn routed_cached(
        &self,
        mut hidden: Matrix,
        caches: &mut [MixerState],
        looping: LoopConfig,
        memory: Option<&Matrix>,
        depths: Option<&mut [usize]>,
    ) -> Result<Matrix, NetworkError> {
        let loop_end = looping.start + looping.len;
        let offset = caches.first().map_or(0, MixerState::len);
        let positions: Vec<usize> = (offset..offset + hidden.rows).collect();
        let (prelude, rest) = caches.split_at_mut(looping.start);
        for (index, cache) in prelude.iter_mut().enumerate() {
            let input = self.fuse(index, hidden, memory).0;
            hidden = self.cached_block(index, &input, cache, 0)?;
        }
        let (looped, coda) = rest.split_at_mut(looping.len * looping.count);
        let mut candidates = vec![true; hidden.rows];
        let mut passes = vec![0; hidden.rows];
        let exited = self.config.mor.as_ref().expect("depth routing").exited;
        for (pass, states) in looped.chunks_mut(looping.len).enumerate() {
            let (active, gates, shift) = self.route_pass(pass, &hidden, &candidates, &positions)?;
            // Runs of rows that take the pass or skip it, in order, so each
            // state sees its positions in sequence.
            let mut output = Matrix::new(hidden.rows, hidden.cols);
            let mut start = 0;
            while start < hidden.rows {
                let taken = active[start];
                let end = (start..hidden.rows)
                    .find(|&row| active[row] != taken)
                    .unwrap_or(hidden.rows);
                if taken {
                    let width = hidden.cols;
                    let mut rows = Matrix::from_vec(
                        end - start,
                        width,
                        hidden.data[start * width..end * width].to_vec(),
                    );
                    let read = memory.map(|memory| {
                        let cols = memory.cols;
                        Matrix::from_vec(
                            end - start,
                            cols,
                            memory.data[start * cols..end * cols].to_vec(),
                        )
                    });
                    for (index, state) in (looping.start..loop_end).zip(states.iter_mut()) {
                        rows = self.fuse(index, rows, read.as_ref()).0;
                        rows = self.cached_block(index, &rows, state, pass)?;
                    }
                    output.data[start * width..end * width].copy_from_slice(&rows.data);
                } else if exited == ExitedRows::Visible {
                    let width = hidden.cols;
                    let rows = Matrix::from_vec(
                        end - start,
                        width,
                        hidden.data[start * width..end * width].to_vec(),
                    );
                    for (index, state) in (looping.start..loop_end).zip(states.iter_mut()) {
                        #[cfg(test)]
                        WRITE_ROWS.set(WRITE_ROWS.get() + rows.rows);
                        self.blocks[index].write_cached(&rows, state)?;
                    }
                } else {
                    states.iter_mut().for_each(|state| state.skip(end - start));
                }
                start = end;
            }
            if pass == 0 && self.config.direct_first() {
                hidden = output;
            } else {
                gate_into(&mut hidden, &output, &active, &gates, shift);
            }
            for (count, _) in passes.iter_mut().zip(&active).filter(|(_, a)| **a) {
                *count += 1;
            }
            candidates = active;
        }
        if let Some(depths) = depths {
            for &count in &passes {
                depths[count - 1] += 1;
            }
        }
        for (index, cache) in (loop_end..self.config.n_layers).zip(coda) {
            let input = self.fuse(index, hidden, memory).0;
            hidden = self.cached_block(index, &input, cache, 0)?;
        }
        Ok(hidden)
    }

    /// Continues `prompt` by `max_new_tokens` ids, returning only the new ones.
    ///
    /// The prompt is prefilled into a fresh set of caches in one pass and each
    /// token after it costs one row of attention. A caller that wants the
    /// tokens as they arrive, or wants to stop on one, uses
    /// [`generate_with`](TransformerLm::generate_with); a caller that wants to
    /// keep the caches for a second turn runs the loop itself.
    ///
    /// ```no_run
    /// # use rusting_brain::{Sampler, TransformerLm};
    /// # let mut model = TransformerLm::load_bin("model.rbw")?;
    /// let mut sampler = Sampler::temperature(0.8, None).top_k(40);
    /// let continuation = model.generate(&[1, 2, 3], 128, &mut sampler)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn generate(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
        sampler: &mut crate::sampling::Sampler,
    ) -> Result<Vec<u32>, NetworkError> {
        self.generate_with(prompt, max_new_tokens, sampler, |_| true)
    }

    /// [`generate`](TransformerLm::generate), calling `on_token` with each id
    /// as it is decoded and stopping early when it returns `false`.
    ///
    /// Decoding a hundred tokens takes as long as a hundred forward passes, so
    /// a caller that prints the result at the end prints nothing for several
    /// seconds. This hands over each token at the point it exists, which is
    /// also where an end-of-text id or a stop sequence is noticed:
    ///
    /// ```no_run
    /// # use rusting_brain::{Sampler, TransformerLm};
    /// # let mut model = TransformerLm::load_bin("model.rbw")?;
    /// # let mut sampler = Sampler::greedy();
    /// # let end_of_text = 0;
    /// let continuation = model.generate_with(&[1, 2, 3], 128, &mut sampler, |id| {
    ///     print!("{id} ");
    ///     id != end_of_text
    /// })?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// The id that stopped the generation is in the returned continuation: it
    /// was sampled, and hiding it would make the two functions disagree about
    /// what the model produced.
    pub fn generate_with(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
        sampler: &mut crate::sampling::Sampler,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<Vec<u32>, NetworkError> {
        self.generate_from(self.decoder(), prompt, max_new_tokens, sampler, on_token)
    }

    /// [`generate`](TransformerLm::generate) for a model with an n-gram
    /// memory, reading `memory`'s rows for every token.
    pub fn generate_memory(
        &self,
        memory: &crate::ngram_memory::NgramMemory,
        prompt: &[u32],
        max_new_tokens: usize,
        sampler: &mut crate::sampling::Sampler,
    ) -> Result<Vec<u32>, NetworkError> {
        self.generate_from(
            self.decoder_memory(memory),
            prompt,
            max_new_tokens,
            sampler,
            |_| true,
        )
    }

    fn generate_from(
        &self,
        mut decoder: Decoder<'_>,
        prompt: &[u32],
        max_new_tokens: usize,
        sampler: &mut crate::sampling::Sampler,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<Vec<u32>, NetworkError> {
        if prompt.is_empty() {
            return Err(NetworkError::InvalidConfig(
                "generation needs at least one prompt token".into(),
            ));
        }
        decoder.feed(prompt)?;
        let mut generated = Vec::with_capacity(max_new_tokens);
        for _ in 0..max_new_tokens {
            // `next` defers the forward pass for the token it returns, so the
            // last one costs none, and a generation that ends exactly on
            // `max_seq_len` does not overflow the caches.
            let next = decoder.next(sampler)?;
            generated.push(next);
            if !on_token(next) {
                break;
            }
        }

        Ok(generated)
    }

    /// Beam search: keeps the `beams` most probable continuations of
    /// `prompt` at each step and returns the best one found.
    ///
    /// A continuation that samples `end` stops there, `end` included, and
    /// gives up its beam, so the search narrows as continuations finish. The
    /// best is the one with the highest mean log-probability per token, so a
    /// short finished continuation does not win only for summing fewer
    /// terms. With `beams` at 1 this is greedy decoding.
    ///
    /// ```no_run
    /// # use rusting_brain::TransformerLm;
    /// # let model = TransformerLm::load_bin("model.rbw")?;
    /// # let end_of_text = 0;
    /// let continuation = model.generate_beam(&[1, 2, 3], 64, 4, Some(end_of_text))?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn generate_beam(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
        beams: usize,
        end: Option<u32>,
    ) -> Result<Vec<u32>, NetworkError> {
        if prompt.is_empty() || beams == 0 {
            return Err(NetworkError::InvalidConfig(
                "beam search needs a prompt token and at least one beam".into(),
            ));
        }
        let mut root = self.decoder();
        root.feed(prompt)?;
        // Each live beam: its session, its continuation, and the summed
        // log-probability of that continuation.
        let mut live = vec![(root, Vec::new(), 0.0f32)];
        let mut finished: Vec<(Vec<u32>, f32)> = Vec::new();
        for _ in 0..max_new_tokens {
            let mut candidates = Vec::new();
            for (parent, (decoder, _, score)) in live.iter_mut().enumerate() {
                let logits = decoder.logits()?;
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let log_sum = max + logits.iter().map(|l| (l - max).exp()).sum::<f32>().ln();
                candidates.extend(
                    logits
                        .iter()
                        .enumerate()
                        .map(|(id, l)| (parent, id as u32, *score + l - log_sum)),
                );
            }
            candidates.sort_by(|a, b| b.2.total_cmp(&a.2));
            let mut next = Vec::with_capacity(beams);
            for &(parent, id, score) in candidates.iter().take(beams) {
                let mut continuation = live[parent].1.clone();
                continuation.push(id);
                if Some(id) == end {
                    finished.push((continuation, score));
                    continue;
                }
                // NOTE: a fork copies the whole cache every step; reuse
                // the parent for its last child if beam search gets hot.
                let mut decoder = live[parent].0.fork()?;
                decoder.push(id)?;
                next.push((decoder, continuation, score));
            }
            live = next;
            if live.is_empty() {
                break;
            }
        }
        finished.extend(
            live.into_iter()
                .map(|(_, continuation, score)| (continuation, score)),
        );
        let mean =
            |(continuation, score): &(Vec<u32>, f32)| score / continuation.len().max(1) as f32;
        Ok(finished
            .into_iter()
            .max_by(|a, b| mean(a).total_cmp(&mean(b)))
            .map(|(continuation, _)| continuation)
            .unwrap_or_default())
    }

    /// [`generate`](TransformerLm::generate) with a greedy sampler, drafted
    /// by a smaller model `draft` that shares this model's vocabulary.
    ///
    /// The draft proposes up to `lookahead` ids one at a time, and this model
    /// scores all of them in one forward pass, keeping the proposals that
    /// match its own greedy choice plus one id of its own. Each round costs one
    /// pass of this model instead of one per id, and the continuation is the
    /// one greedy decoding gives, up to near-ties in the logits that the
    /// multi-row pass can round the other way.
    ///
    /// ```no_run
    /// # use rusting_brain::TransformerLm;
    /// # let model = TransformerLm::load_bin("model.rbw")?;
    /// # let draft = TransformerLm::load_bin("draft.rbw")?;
    /// let continuation = model.generate_speculative(&draft, &[1, 2, 3], 128, 4)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn generate_speculative(
        &self,
        draft: &TransformerLm,
        prompt: &[u32],
        max_new_tokens: usize,
        lookahead: usize,
    ) -> Result<Vec<u32>, NetworkError> {
        let mut greedy = crate::sampling::Sampler::greedy();
        self.generate_speculative_with(draft, prompt, max_new_tokens, lookahead, &mut greedy)
    }

    /// [`generate_speculative`](TransformerLm::generate_speculative) with any
    /// sampler: the continuation is distributed as `generate` with `sampler`
    /// would draw it from this model, whatever the draft proposes.
    ///
    /// Both models are sampled with the same settings. A proposal `x` that the
    /// draft gave probability `q(x)` is kept with probability
    /// `min(1, p(x) / q(x))` under this model's `p`; the first one refused is
    /// replaced by a draw from what is left of `p` once `q` is taken out,
    /// `max(0, p - q)`, which is exactly the mass the acceptance test
    /// under-counts. A greedy sampler reduces this to the greedy scheme.
    ///
    /// ```no_run
    /// # use rusting_brain::{Sampler, TransformerLm};
    /// # let model = TransformerLm::load_bin("model.rbw")?;
    /// # let draft = TransformerLm::load_bin("draft.rbw")?;
    /// let mut sampler = Sampler::temperature(0.8, Some(7)).top_k(40);
    /// let continuation = model.generate_speculative_with(&draft, &[1, 2, 3], 128, 4, &mut sampler)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn generate_speculative_with(
        &self,
        draft: &TransformerLm,
        prompt: &[u32],
        max_new_tokens: usize,
        lookahead: usize,
        sampler: &mut crate::sampling::Sampler,
    ) -> Result<Vec<u32>, NetworkError> {
        if prompt.is_empty() {
            return Err(NetworkError::InvalidConfig(
                "generation needs at least one prompt token".into(),
            ));
        }
        if draft.embedding.vocab_size() != self.embedding.vocab_size() {
            return Err(NetworkError::InvalidConfig(format!(
                "the draft model has {} tokens, this model {}",
                draft.embedding.vocab_size(),
                self.embedding.vocab_size()
            )));
        }
        let mut target = self.decoder();
        let mut proposer = draft.decoder();
        target.rewrite(0, prompt)?;
        proposer.rewrite(0, prompt)?;
        let capacity = self.config.max_seq_len.min(draft.config.max_seq_len);

        let mut generated = Vec::with_capacity(max_new_tokens);
        while generated.len() < max_new_tokens {
            let base = target.history.len();
            let proposals = lookahead
                .min(max_new_tokens - generated.len() - 1)
                .min(capacity.saturating_sub(base));
            let (proposal, drafted): (Vec<u32>, Vec<Vec<f32>>) = (0..proposals)
                .map(|_| proposer.propose(sampler))
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .unzip();
            let logits = target.score(&proposal)?;
            let mut accepted = 0;
            let own = loop {
                let p =
                    sampler.probabilities(logits.row(accepted), &target.history[..base + accepted]);
                if accepted == proposals {
                    break sampler.draw(&p);
                }
                let (x, q) = (proposal[accepted] as usize, &drafted[accepted]);
                if sampler.uniform() * q[x] < p[x] {
                    accepted += 1;
                    continue;
                }
                let rest: Vec<f32> = p.iter().zip(q).map(|(p, q)| (p - q).max(0.0)).collect();
                // All of `p` under `q` leaves nothing; only rounding gets here.
                break match rest.iter().sum::<f32>() > 0.0 {
                    true => sampler.draw(&rest),
                    false => sampler.draw(&p),
                };
            };
            generated.extend_from_slice(&proposal[..accepted]);
            generated.push(own);
            target.rewrite(base + accepted, &[own])?;
            proposer.rewrite(base + accepted, &[own])?;
        }
        Ok(generated)
    }

    /// Greedy decoding drafted by this model's own MTP head.
    ///
    /// Each round the trunk's greedy id is followed by up to `depth` ids the
    /// head proposes, one per depth, and one trunk pass over all of them keeps
    /// the proposals that match the trunk's own greedy choice. The output is
    /// what [`generate`](TransformerLm::generate) with a greedy sampler gives,
    /// up to near-ties that the multi-row pass can round the other way.
    /// Decoding stops after `max_new_tokens` ids or after `stop`, which is
    /// kept. A model without a head decodes greedily one id per pass.
    ///
    /// A rejected draft is dropped from the caches: attention and MLA caches
    /// truncate, and a Gated DeltaNet layer goes back to the state it
    /// recorded after the last accepted id, with nothing run again.
    ///
    /// ```no_run
    /// # use rusting_brain::TransformerLm;
    /// # let model = TransformerLm::load_bin("model.rbw")?;
    /// let continuation = model.generate_self_speculative(&[1, 2, 3], 128, Some(0))?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn generate_self_speculative(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
        stop: Option<u32>,
    ) -> Result<Vec<u32>, NetworkError> {
        Ok(self.self_speculative(prompt, max_new_tokens, stop)?.0)
    }

    /// [`generate_self_speculative`](Self::generate_self_speculative), also
    /// counting the drafted and the accepted ids.
    pub(crate) fn self_speculative(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
        stop: Option<u32>,
    ) -> Result<(Vec<u32>, usize, usize), NetworkError> {
        if prompt.is_empty() {
            return Err(NetworkError::InvalidConfig(
                "generation needs at least one prompt token".into(),
            ));
        }
        let mut greedy = crate::sampling::Sampler::greedy();
        let mut pick = |logits: &Matrix, row: usize| greedy.pick(logits.row(row), &[]);
        let d_model = self.config.d_model;
        let depth = match (&self.mtp, &self.config.mtp) {
            (Some(_), Some(config)) => config.depth,
            _ => 0,
        };
        let mut caches = Trunk::new(self)?;
        // A window keeps room for a rejected draft, so a cut stays in cache.
        for cache in &mut caches.host {
            cache.set_slack(depth);
        }
        #[cfg(feature = "cuda")]
        if let Some(kv) = &mut caches.device {
            kv.set_slack(depth);
        }
        // Per depth: a cache and the output rows `h^k` of the positions
        // whose inputs are all accepted, which the cache holds too.
        let mut heads: Vec<(HeadCache, Vec<f32>)> = match &self.mtp {
            Some(head) => (0..depth)
                .map(|_| Ok((HeadCache::new(self, head)?, Vec::new())))
                .collect::<Result<_, NetworkError>>()?,
            None => Vec::new(),
        };
        let (logits, hidden) = caches.run(self, prompt)?;
        // `h^0` of every position the trunk caches hold.
        let mut trunk = hidden.data;
        let mut own = pick(&logits, logits.rows - 1);
        let mut tokens = prompt.to_vec();
        let mut generated = Vec::with_capacity(max_new_tokens);
        let (mut drafted, mut accepted) = (0, 0);
        while generated.len() < max_new_tokens {
            generated.push(own);
            tokens.push(own);
            if Some(own) == stop || generated.len() == max_new_tokens {
                break;
            }
            // The trunk holds positions `..n`; `own` is token `n`.
            let n = tokens.len() - 1;
            let room = depth
                .min(max_new_tokens - generated.len())
                .min(self.config.max_seq_len.saturating_sub(n + 1));
            let mut drafts: Vec<u32> = Vec::with_capacity(room);
            let mut below: Vec<f32> = Vec::new();
            if let Some(head) = &self.mtp {
                for (k, (state, rows)) in heads.iter_mut().enumerate().take(room) {
                    let k = k + 1;
                    // Depth `k` at position `i` reads `h^{k-1}_i` and token
                    // `i + k`, a draft where that is past `n`.
                    let start = state.len();
                    let ids: Vec<u32> = (start..n)
                        .map(|i| match tokens.get(i + k) {
                            Some(&id) => id,
                            None => drafts[i + k - n - 1],
                        })
                        .collect();
                    let source = if k == 1 { &trunk } else { &below };
                    let (output, logits) =
                        state.forward(self, head, &source[start * d_model..], &ids)?;
                    drafts.push(pick(&logits, 0));
                    rows.truncate(start * d_model);
                    rows.extend_from_slice(&output.data);
                    below.clone_from(rows);
                    // Positions up to `n - k` read accepted tokens only.
                    let keep = (n + 1).saturating_sub(k);
                    // A window cache that dropped positions starts over; the
                    // next round re-reads every row from `rows` and `trunk`.
                    state.truncate(if state.can_truncate_to(keep) { keep } else { 0 });
                    rows.truncate(keep * d_model);
                }
            }
            drafted += drafts.len();

            let run: Vec<u32> = std::iter::once(own).chain(drafts.iter().copied()).collect();
            caches.record()?;
            let (logits, hidden) = caches.run(self, &run)?;
            trunk.extend_from_slice(&hidden.data);
            let mut kept = 0;
            own = loop {
                let choice = pick(&logits, kept);
                if kept == drafts.len() || choice != drafts[kept] {
                    break choice;
                }
                kept += 1;
            };
            accepted += kept;
            if let Some(at) = drafts[..kept].iter().position(|&id| Some(id) == stop) {
                generated.extend_from_slice(&drafts[..=at]);
                break;
            }
            generated.extend_from_slice(&drafts[..kept]);
            tokens.extend_from_slice(&drafts[..kept]);
            let positions = n + 1 + kept;
            caches.truncate(self, &tokens[..positions])?;
            trunk.truncate(positions * d_model);
        }
        Ok((generated, drafted, accepted))
    }
}

/// One MTP depth's cache in [`TransformerLm::self_speculative`]: a host mixer
/// state, or a device cache of the head's block when the model is on a device
/// and that block can drop positions.
enum HeadCache {
    Host(MixerState),
    #[cfg(feature = "cuda")]
    Device(Box<crate::gpu_model::DeviceKv>),
}

impl HeadCache {
    fn new(model: &TransformerLm, head: &crate::mtp::MtpHead) -> Result<Self, NetworkError> {
        #[cfg(feature = "cuda")]
        if let Some(context) = &model.device
            && !matches!(head.block.mixer, Mixer::GatedDelta(_))
        {
            return crate::gpu_model::DeviceKv::of_blocks(
                &[&head.block],
                model.int8_decode,
                context,
                1,
            )
            .map(|kv| Self::Device(Box::new(kv)));
        }
        Ok(Self::Host(model.mixer_state(&head.block.mixer)))
    }

    fn len(&self) -> usize {
        match self {
            Self::Host(state) => state.len(),
            #[cfg(feature = "cuda")]
            Self::Device(kv) => kv.len(),
        }
    }

    fn can_truncate_to(&self, positions: usize) -> bool {
        match self {
            Self::Host(state) => state.can_truncate_to(positions),
            #[cfg(feature = "cuda")]
            Self::Device(kv) => kv.keeps(positions),
        }
    }

    fn truncate(&mut self, positions: usize) {
        match self {
            Self::Host(state) => state.truncate(positions),
            #[cfg(feature = "cuda")]
            Self::Device(kv) => kv.truncate(positions),
        }
    }

    /// `h^k` of the new positions, whose `h^{k-1}` rows are `hidden`, and the
    /// logits of the last one.
    fn forward(
        &mut self,
        model: &TransformerLm,
        head: &crate::mtp::MtpHead,
        hidden: &[f32],
        ids: &[u32],
    ) -> Result<(Matrix, Matrix), NetworkError> {
        let d_model = model.config.d_model;
        match self {
            Self::Host(state) => {
                let input = Matrix::from_vec(ids.len(), d_model, hidden.to_vec());
                let output = head.forward_cached(&input, &model.embedding.forward(ids)?, state)?;
                let last = Matrix::from_vec(1, d_model, output.row(output.rows - 1).to_vec());
                let logits = model.head_forward(&model.final_norm.forward(&last));
                Ok((output, logits))
            }
            #[cfg(feature = "cuda")]
            Self::Device(kv) => {
                let context = model.device.as_ref().expect("made with a device");
                let drafted = crate::gpu_model::decode_mtp(model, context, hidden, ids, kv)?;
                model.check_device()?;
                Ok(drafted)
            }
        }
    }
}

/// The trunk of [`TransformerLm::generate_self_speculative`]: host caches, or
/// a device cache when the model is on a device.
struct Trunk {
    host: Vec<MixerState>,
    #[cfg(feature = "cuda")]
    device: Option<crate::gpu_model::DeviceKv>,
    /// The device's length and recurrent states before the last verifying
    /// run, when it has a Gated DeltaNet layer.
    #[cfg(feature = "cuda")]
    snapshot: Option<(usize, Vec<Option<crate::gpu_gated_delta::DecodeState>>)>,
}

impl Trunk {
    fn new(model: &TransformerLm) -> Result<Self, NetworkError> {
        Ok(Self {
            host: model.new_mixer_states(),
            #[cfg(feature = "cuda")]
            device: match &model.device {
                Some(context) => {
                    let mut kv = crate::gpu_model::DeviceKv::new(model, context, 1)?;
                    kv.hidden = Some(Matrix::new(0, 0));
                    Some(kv)
                }
                None => None,
            },
            #[cfg(feature = "cuda")]
            snapshot: None,
        })
    }

    /// Remembers the state before a verifying run, so that a rejected draft
    /// goes back to it.
    fn record(&mut self) -> Result<(), NetworkError> {
        self.host.iter_mut().for_each(MixerState::record_snapshots);
        #[cfg(feature = "cuda")]
        if let Some(kv) = &self.device {
            self.snapshot = if kv.can_truncate() {
                None
            } else {
                Some((kv.len(), kv.snapshot()?))
            };
        }
        Ok(())
    }

    /// Every row's logits and trunk output `h^0`.
    fn run(
        &mut self,
        model: &TransformerLm,
        ids: &[u32],
    ) -> Result<(Matrix, Matrix), NetworkError> {
        #[cfg(feature = "cuda")]
        if let (Some(kv), Some(context)) = (&mut self.device, &model.device) {
            model.check_length(ids.len(), kv.len())?;
            let valid = vec![1; ids.len()];
            let logits =
                crate::gpu_model::decode(model, context, ids, kv, ids.len(), &valid, None, None)?;
            model.check_device()?;
            let hidden = kv.hidden.take().expect("asked for in new");
            kv.hidden = Some(Matrix::new(0, 0));
            return Ok((logits, hidden));
        }
        model.forward_cached_hidden(ids, &mut self.host)
    }

    /// Keeps the first `tokens.len()` positions, which are `tokens`.
    fn truncate(&mut self, model: &TransformerLm, tokens: &[u32]) -> Result<(), NetworkError> {
        #[cfg(feature = "cuda")]
        if let Some(kv) = &mut self.device {
            if !kv.keeps(tokens.len()) {
                // A window that dropped positions the cut needs.
                kv.truncate(0);
                self.run(model, tokens)?;
                return Ok(());
            }
            if kv.can_truncate() || kv.len() <= tokens.len() {
                kv.truncate(tokens.len());
                return Ok(());
            }
            // A Gated DeltaNet state cannot drop positions: back to the
            // snapshot before the verifying run and feed the accepted ids
            // again, or, without one, re-prefill from 0.
            let at = match self.snapshot.take() {
                Some((at, states)) if at <= tokens.len() && kv.keeps(at) => {
                    kv.restore(states, at);
                    at
                }
                _ => {
                    kv.truncate(0);
                    0
                }
            };
            self.run(model, &tokens[at..])?;
            return Ok(());
        }
        // A window cache that dropped positions the cut needs: every layer
        // re-prefills the kept tokens. The slack set in `self_speculative`
        // keeps this off the rejected-draft path.
        let cut = tokens.len();
        if !self.host.iter().all(|cache| cache.can_truncate_to(cut)) {
            self.host.iter_mut().for_each(|cache| cache.truncate(0));
            model.forward_cached_hidden(tokens, &mut self.host)?;
            return Ok(());
        }
        for cache in &mut self.host {
            cache.truncate(cut);
        }
        Ok(())
    }
}

impl TransformerLm {
    /// A decoding session that keeps its caches between turns.
    ///
    /// [`generate`](TransformerLm::generate) throws the caches away when it
    /// returns, so a chat loop re-reads the whole conversation on every turn —
    /// quadratic work in the number of turns, and the second turn of a long
    /// conversation is the expensive one. A [`Decoder`] holds them:
    ///
    /// ```no_run
    /// # use rusting_brain::{Sampler, TransformerLm};
    /// # let model = TransformerLm::load_bin("model.rbw")?;
    /// # let mut sampler = Sampler::greedy();
    /// let mut decoder = model.decoder();
    /// decoder.feed(&[1, 2, 3])?;                  // prompt
    /// let reply: Vec<u32> = (0..20).map(|_| decoder.next(&mut sampler)).collect::<Result<_, _>>()?;
    /// decoder.feed(&[4, 5])?;                     // the user's next turn
    /// let second = decoder.next(&mut sampler)?;   // no re-read of anything above
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn decoder(&self) -> Decoder<'_> {
        let depths = match (&self.config.mor, self.config.looping) {
            (Some(_), Some(looping)) => looping.count,
            _ => 0,
        };
        Decoder {
            caches: self.new_mixer_states(),
            model: self,
            memory: None,
            depths: vec![0; depths],
            history: Vec::new(),
            logits: None,
            pending: None,
            #[cfg(feature = "cuda")]
            device: None,
        }
    }

    /// A [`decoder`](Self::decoder) for a model with an n-gram memory: each
    /// token reads `memory`'s rows, hashed from the session's history.
    pub fn decoder_memory<'a>(
        &'a self,
        memory: &'a crate::ngram_memory::NgramMemory,
    ) -> Decoder<'a> {
        Decoder {
            memory: Some(memory),
            ..self.decoder()
        }
    }

    /// A [`Decoder`] over `sequences` independent sequences decoded in step.
    ///
    /// One token per sequence is one forward pass over `sequences` rows, so
    /// on a device the weights are read once for all of them instead of once
    /// each, which is where a single sequence's decode spends its time.
    /// Prompts may differ in length:
    ///
    /// ```no_run
    /// # use rusting_brain::{Sampler, TransformerLm};
    /// # let model = TransformerLm::load_bin("model.rbw")?;
    /// # let mut sampler = Sampler::greedy();
    /// let mut decoder = model.batch_decoder(2)?;
    /// decoder.feed(&[&[1, 2, 3], &[4, 5]])?;
    /// let step: Vec<u32> = decoder.next(&mut sampler)?; // one id per sequence
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn batch_decoder(&self, sequences: usize) -> Result<BatchDecoder<'_>, NetworkError> {
        if sequences == 0 {
            return Err(NetworkError::InvalidConfig(
                "a batch decoder needs at least one sequence".into(),
            ));
        }
        Ok(BatchDecoder {
            model: self,
            caches: (0..sequences).map(|_| self.new_mixer_states()).collect(),
            histories: vec![Vec::new(); sequences],
            logits: None,
            pending: None,
            #[cfg(feature = "cuda")]
            device: None,
        })
    }

    /// Replaces every projection weight with one `i8` per value and a scale per
    /// row, and drops the gradients and Adam moments. Returns the bytes the
    /// weights now occupy.
    ///
    /// A CPU decode step reads every active weight once, so it is bound by
    /// memory bandwidth: a quarter of the bytes is most of the way to a quarter
    /// of the time. Rounding to 255 levels per row costs about 0.4% relative
    /// error per weight, which generation absorbs.
    ///
    /// One-way. The `f32` weights are gone afterwards, so
    /// [`train_step`](TransformerLm::train_step),
    /// [`backward`](TransformerLm::backward), `save_bin` and `to_cuda` all
    /// refuse rather than write out or train on rounded weights.
    ///
    /// ```no_run
    /// # use rusting_brain::{Sampler, TransformerLm};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut model = TransformerLm::load_bin("model.rbw")?;
    /// let bytes = model.quantize()?;
    /// println!("{} MiB of weights", bytes / (1024 * 1024));
    /// let continuation = model.generate(&[1, 2, 3], 128, &mut Sampler::greedy())?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn quantize(&mut self) -> Result<usize, NetworkError> {
        self.check_attention_mixers("be quantized")?;
        let mut bytes = self.embedding.weight.quantize();
        for block in &mut self.blocks {
            for linear in block.linears_mut() {
                bytes += linear.weight.quantize();
            }
        }
        if let Some(head) = &mut self.lm_head {
            bytes += head.weight.quantize();
        }
        Ok(bytes)
    }

    /// [`quantize`](TransformerLm::quantize) with every projection inside the
    /// blocks at 4 bits a weight, on `codebook`, with one scale per 64
    /// weights of a row. The embedding table and an untied output head stay
    /// int8: they are a small share of the weights and the most sensitive to
    /// rounding. Returns the bytes the quantized weights now occupy.
    ///
    /// Host only for now: a 4-bit model refuses `to_cuda`. The same one-way
    /// rules as `quantize` apply.
    ///
    /// ```no_run
    /// # use rusting_brain::TransformerLm;
    /// # use rusting_brain::quantized::Codebook;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut model = TransformerLm::load_bin("model.rbw")?;
    /// let bytes = model.quantize_4bit(Codebook::Nf4)?;
    /// println!("{} MiB of weights", bytes / (1024 * 1024));
    /// # Ok(())
    /// # }
    /// ```
    pub fn quantize_4bit(
        &mut self,
        codebook: crate::quantized::Codebook,
    ) -> Result<usize, NetworkError> {
        self.check_attention_mixers("be quantized")?;
        let mut bytes = self.embedding.weight.quantize();
        for block in &mut self.blocks {
            for linear in block.linears_mut() {
                bytes += linear.weight.quantize_4bit(codebook);
            }
        }
        if let Some(head) = &mut self.lm_head {
            bytes += head.weight.quantize();
        }
        Ok(bytes)
    }

    /// Rounds every weight [`quantize`](TransformerLm::quantize) would round
    /// through the int8 grid in the forward pass, while the stored weights and
    /// the optimizer stay in full precision.
    ///
    /// This is quantization-aware training: what backpropagates is the loss of
    /// the rounded model, so the weights settle where rounding costs least and
    /// the accuracy `quantize` gives up afterwards shrinks. The backward pass
    /// is a straight-through estimator: it differentiates as though the
    /// rounding were the identity, rounding having a derivative of zero almost
    /// everywhere.
    ///
    /// It covers the embedding table, every projection in every block and an
    /// untied output head, which is the set `quantize` replaces. A forward pass
    /// costs one rounding pass over each of those weights, so this is usually
    /// worth turning on for the last part of a run rather than all of it.
    ///
    /// CPU only: device training never reads these weights, so a model on a
    /// device reports that rather than training as though the flag had taken.
    ///
    /// ```no_run
    /// # use rusting_brain::{Precision, TransformerLm};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// # let mut model = TransformerLm::load_bin("model.rbw")?;
    /// # let sequences: Vec<Vec<u32>> = Vec::new();
    /// // The last part of a run, once the loss has mostly settled.
    /// model.quantization_aware(true)?;
    /// for batch in &sequences {
    ///     model.train_step(&[batch])?;
    /// }
    /// model.quantization_aware(false)?;
    /// model.save_bin("model.q8.rbw", Precision::Q8)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn quantization_aware(&mut self, enabled: bool) -> Result<(), NetworkError> {
        self.check_full_precision("train quantization-aware")?;
        self.check_attention_mixers("train quantization-aware")?;
        self.check_not_on_device("train quantization-aware")?;
        self.embedding.weight.set_fake_quantize(enabled);
        for block in &mut self.blocks {
            for linear in block.linears_mut() {
                linear.weight.set_fake_quantize(enabled);
            }
        }
        if let Some(head) = &mut self.lm_head {
            head.weight.set_fake_quantize(enabled);
        }
        Ok(())
    }

    /// Whether [`quantization_aware`](TransformerLm::quantization_aware) is on.
    pub fn is_quantization_aware(&self) -> bool {
        self.embedding.weight.is_fake_quantized()
    }

    /// Whether [`quantize`](TransformerLm::quantize) has been called.
    pub fn is_quantized(&self) -> bool {
        self.embedding.weight.quantized.is_some()
    }

    fn check_not_quantized(&self, action: &str) -> Result<(), NetworkError> {
        if self.is_quantized() {
            return Err(NetworkError::InvalidConfig(format!(
                "this model was quantized for inference, so it cannot {action}"
            )));
        }
        Ok(())
    }

    /// [`TransformerLm::check_not_quantized`], and also no quantized LoRA base:
    /// what needs the base weights in full precision.
    fn check_full_precision(&self, action: &str) -> Result<(), NetworkError> {
        self.check_not_quantized(action)?;
        if self.has_quantized_base() {
            return Err(NetworkError::InvalidConfig(format!(
                "this model's LoRA base is quantized, so it cannot {action}; save the adapter \
                 with save_lora instead"
            )));
        }
        Ok(())
    }

    /// Attaches a low-rank adapter to every attention and feed-forward
    /// projection and freezes everything else.
    ///
    /// This is the fine-tuning shape: the base weights keep their values but
    /// lose their gradient and Adam moments, so a model that needed four
    /// weight-sized buffers to train now needs one plus the adapters. The
    /// adapters start at zero, so the first forward pass after this call
    /// returns exactly what the base model returned.
    ///
    /// The MoE router is left alone. Everything else the training loop already
    /// does — [`train_step_batch`](TransformerLm::train_step_batch),
    /// [`step`](TransformerLm::step), [`save_bin`](TransformerLm::save_bin),
    /// `to_cuda` — keeps working unchanged; the
    /// frozen parameters simply ignore the step.
    ///
    /// Call this while the model is on the host. A device-resident model has
    /// already allocated the gradients and moments freezing would release, so
    /// attaching there would cost the memory the adapter exists to save.
    ///
    /// ```no_run
    /// # use rusting_brain::{LoraConfig, TransformerLm};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut model = TransformerLm::load_bin("base.rbw")?;
    /// model.add_lora(LoraConfig::new(16).alpha(32.0))?;
    /// // ... train ...
    /// model.save_lora("adapter.rbl")?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn add_lora(&mut self, lora: LoraConfig) -> Result<(), NetworkError> {
        self.check_not_quantized("take a LoRA adapter")?;
        self.check_attention_mixers("take a LoRA adapter")?;
        // The depth routers and fusion points would sit frozen beside the
        // adapters, and no path trains or serves that mix yet.
        if self.config.mor.is_some() || self.config.ngram_memory.is_some() {
            return Err(NetworkError::InvalidConfig(
                "a model with depth routing or an n-gram memory cannot take a LoRA adapter yet"
                    .into(),
            ));
        }
        if lora.rank == 0 {
            return Err(NetworkError::InvalidConfig(
                "lora rank must be non-zero".into(),
            ));
        }
        if self.config.lora.is_some() {
            return Err(NetworkError::InvalidConfig(
                "this model already has a LoRA adapter; merge it first".into(),
            ));
        }
        self.check_not_on_device("take a LoRA adapter")?;
        self.config.lora = Some(lora);
        self.attach_lora(lora);
        Ok(())
    }

    /// Puts the frozen flags back after a snapshot that carried the adapters
    /// but not the flags. Freezing everything and then thawing the adapters
    /// avoids a second traversal that could disagree with `params_mut`.
    fn refreeze_for_lora(&mut self) {
        for param in self.params_mut() {
            param.freeze();
        }
        for block in &mut self.blocks {
            for linear in block.lora_linears_mut() {
                if let Some(lora) = &mut linear.lora {
                    for param in lora.params_mut() {
                        param.unfreeze();
                    }
                }
            }
        }
    }

    fn attach_lora(&mut self, lora: LoraConfig) {
        for param in self.params_mut() {
            param.freeze();
        }
        let mut rng = StdRng::seed_from_u64(lora.seed);
        for block in &mut self.blocks {
            for linear in block.lora_linears_mut() {
                linear.attach_lora(lora.rank, lora.alpha, &mut rng);
            }
        }
    }

    /// Folds every adapter into the weight it adapts and unfreezes the model.
    ///
    /// What comes out is an ordinary model that predicts what the adapted one
    /// predicted, with no adapters left to carry and no inference cost over the
    /// base. It is the only way to get a trained adapter through
    /// [`quantize`](TransformerLm::quantize), and, like
    /// [`add_lora`](TransformerLm::add_lora), it runs on the host: call
    /// `to_cpu` first.
    pub fn merge_lora(&mut self) -> Result<(), NetworkError> {
        self.check_full_precision("merge a LoRA adapter")?;
        self.check_not_on_device("merge a LoRA adapter")?;
        for block in &mut self.blocks {
            for linear in block.lora_linears_mut() {
                linear.merge_lora();
            }
        }
        for param in self.params_mut() {
            param.unfreeze();
        }
        self.config.lora = None;
        Ok(())
    }

    /// Stores every adapted projection's frozen base weight as int8 with one
    /// scale per row, the [`Precision::Q8`] scheme, so fine-tuning holds the
    /// base in a quarter of the memory: the QLoRA recipe, at int8.
    ///
    /// The adapters stay FP32 and train as before, against the rounded base.
    /// On a device the base is uploaded as int8 and widened into each weight
    /// pack as it is built. The embedding, the norms, the output head and a
    /// MoE router keep full precision.
    ///
    /// One-way, like [`quantize`](TransformerLm::quantize): the model can then
    /// train, generate and [`save_lora`](TransformerLm::save_lora), but not
    /// `merge_lora` or `save_bin`. Load a full-precision base and the saved
    /// adapter to merge. Call it on the host, after
    /// [`add_lora`](TransformerLm::add_lora); returns the bytes the int8 bases
    /// take.
    ///
    /// ```no_run
    /// # use rusting_brain::{LoraConfig, TransformerLm};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut model = TransformerLm::load_hf("TinyLlama-1.1B", 2048)?;
    /// model.add_lora(LoraConfig::new(16))?;
    /// model.quantize_lora_base()?;
    /// // `to_cuda` here, train_step as usual, then:
    /// model.save_lora("adapter.rbl")?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn quantize_lora_base(&mut self) -> Result<usize, NetworkError> {
        self.quantize_lora_base_with(crate::param::Param::quantize)
    }

    /// [`quantize_lora_base`](TransformerLm::quantize_lora_base) at 4 bits a
    /// weight on `codebook`, with a scale per block of 64: the QLoRA recipe
    /// proper with [`Codebook::Nf4`](crate::quantized::Codebook::Nf4), an
    /// eighth of the FP32 base's memory against a quarter at int8.
    ///
    /// ```no_run
    /// # use rusting_brain::{LoraConfig, TransformerLm, quantized::Codebook};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut model = TransformerLm::load_hf("TinyLlama-1.1B", 2048)?;
    /// model.add_lora(LoraConfig::new(16))?;
    /// model.quantize_lora_base_4bit(Codebook::Nf4)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn quantize_lora_base_4bit(
        &mut self,
        codebook: crate::quantized::Codebook,
    ) -> Result<usize, NetworkError> {
        self.quantize_lora_base_with(|weight| weight.quantize_4bit(codebook))
    }

    fn quantize_lora_base_with(
        &mut self,
        quantize: impl Fn(&mut crate::param::Param) -> usize,
    ) -> Result<usize, NetworkError> {
        self.check_not_quantized("quantize its LoRA base")?;
        self.check_not_on_device("quantize its LoRA base")?;
        if !self.has_lora() {
            return Err(NetworkError::InvalidConfig(
                "quantize_lora_base needs a LoRA adapter; call add_lora first".into(),
            ));
        }
        let mut bytes = 0;
        for block in &mut self.blocks {
            for linear in block.lora_linears_mut() {
                bytes += quantize(&mut linear.weight);
            }
        }
        Ok(bytes)
    }

    /// Whether [`quantize_lora_base`](TransformerLm::quantize_lora_base) or
    /// [`quantize_lora_base_4bit`](TransformerLm::quantize_lora_base_4bit) has
    /// run.
    pub fn has_quantized_base(&self) -> bool {
        // `quantize_lora_base` converts every adapted projection at once, and
        // every block's query projection is one.
        self.blocks
            .iter()
            .any(|block| block.mixer.query().weight.quantized.is_some())
    }

    /// Whether [`add_lora`](TransformerLm::add_lora) is in effect.
    pub fn has_lora(&self) -> bool {
        self.config.lora.is_some()
    }

    /// Every parameter the optimizer will actually move: the adapters alone
    /// once [`add_lora`](TransformerLm::add_lora) has run, and the whole model
    /// otherwise.
    pub fn trainable_params_mut(&mut self) -> Vec<&mut Param> {
        self.params_mut()
            .into_iter()
            .filter(|param| !param.is_frozen())
            .collect()
    }

    /// How many weights a training step updates.
    pub fn trainable_parameters(&mut self) -> usize {
        self.trainable_params_mut()
            .iter()
            .map(|param| param.len())
            .sum()
    }

    /// Writes the adapter weights alone, which is the point of training one:
    /// a rank-16 adapter over a 50M-parameter model is a few megabytes, and
    /// several of them share one base checkpoint.
    ///
    /// Read back by [`load_lora`](TransformerLm::load_lora) onto a base model
    /// that [`add_lora`](TransformerLm::add_lora) has prepared the same way.
    pub fn save_lora<P: AsRef<Path>>(&mut self, path: P) -> Result<(), NetworkError> {
        let lora = self.config.lora.ok_or_else(|| {
            NetworkError::InvalidConfig("this model has no LoRA adapter to save".into())
        })?;
        #[cfg(feature = "cuda")]
        self.sync_from_device()?;
        let header = serde_json::to_vec(&lora)?;

        let file = std::fs::File::create(path)?;
        let mut writer = std::io::BufWriter::new(file);
        writer.write_all(LORA_MAGIC)?;
        writer.write_all(&(header.len() as u64).to_le_bytes())?;
        writer.write_all(&header)?;

        let params = self.trainable_params_mut();
        writer.write_all(&(params.len() as u64).to_le_bytes())?;
        for param in params {
            writer.write_all(&(param.value.rows as u64).to_le_bytes())?;
            writer.write_all(&(param.value.cols as u64).to_le_bytes())?;
            let bytes: Vec<u8> = param
                .value
                .data
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            writer.write_all(&bytes)?;
        }
        writer.flush()?;
        Ok(())
    }

    /// Restores adapter weights written by [`save_lora`](TransformerLm::save_lora).
    ///
    /// The model must already carry adapters of the same shape, so the usual
    /// sequence is `load_bin` the base, `add_lora` with the same
    /// [`LoraConfig`], then this. Fails closed on any mismatch rather than
    /// loading part of an adapter.
    pub fn load_lora<P: AsRef<Path>>(&mut self, path: P) -> Result<(), NetworkError> {
        let file = std::fs::File::open(path)?;
        let file_length = file.metadata()?.len();
        let mut reader = std::io::BufReader::new(file);

        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        if &magic != LORA_MAGIC {
            return Err(NetworkError::InvalidSnapshot(
                "not a RustingBrain LoRA file".into(),
            ));
        }
        let mut word = [0u8; 8];
        reader.read_exact(&mut word)?;
        let header_length = u64::from_le_bytes(word);
        if header_length > file_length {
            return Err(NetworkError::InvalidSnapshot(format!(
                "adapter file header claims {header_length} bytes, the file has {file_length}"
            )));
        }
        let mut header = vec![0u8; header_length as usize];
        reader.read_exact(&mut header)?;
        let header: LoraConfig = serde_json::from_slice(&header)?;
        match self.config.lora {
            Some(lora) if lora == header => {}
            Some(lora) => {
                return Err(NetworkError::InvalidSnapshot(format!(
                    "adapter file holds rank {} alpha {}, this model has rank {} alpha {}",
                    header.rank, header.alpha, lora.rank, lora.alpha
                )));
            }
            None => {
                return Err(NetworkError::InvalidSnapshot(
                    "this model has no LoRA adapter to load into; call add_lora first".into(),
                ));
            }
        }

        reader.read_exact(&mut word)?;
        let count = u64::from_le_bytes(word) as usize;
        let params = self.trainable_params_mut();
        if count != params.len() {
            return Err(NetworkError::InvalidSnapshot(format!(
                "adapter file holds {count} parameters, this model has {}",
                params.len()
            )));
        }
        for param in params {
            reader.read_exact(&mut word)?;
            let rows = u64::from_le_bytes(word) as usize;
            reader.read_exact(&mut word)?;
            let cols = u64::from_le_bytes(word) as usize;
            if rows != param.value.rows || cols != param.value.cols {
                return Err(NetworkError::InvalidSnapshot(format!(
                    "adapter file has a {rows}x{cols} parameter where the model has {}x{}",
                    param.value.rows, param.value.cols
                )));
            }
            let mut bytes = vec![0u8; rows * cols * 4];
            reader.read_exact(&mut bytes)?;
            for (slot, chunk) in param.value.data.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *slot = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        Ok(())
    }

    /// Refuses `action` on a model with a layer that is not attention,
    /// naming that layer's mixer.
    pub(crate) fn check_attention_mixers(&self, action: &str) -> Result<(), NetworkError> {
        match self
            .blocks
            .iter()
            .enumerate()
            .find(|(_, block)| !matches!(block.mixer, Mixer::Attention(_)))
        {
            Some((layer, block)) => Err(NetworkError::InvalidConfig(format!(
                "a model with {:?} mixers (layer {layer}) cannot {action}; only attention \
                 layers can",
                block.mixer.kind()
            ))),
            None => Ok(()),
        }
    }

    /// Depth routing runs on the host only so far.
    #[cfg_attr(not(feature = "xla"), allow(dead_code))]
    fn check_host_only(&self, backend: &str) -> Result<(), NetworkError> {
        if self.config.mor.is_some() {
            return Err(NetworkError::InvalidConfig(format!(
                "the {backend} backend does not run depth routing (config.mor) yet"
            )));
        }
        if self.config.ngram_memory.is_some() {
            return Err(NetworkError::InvalidConfig(format!(
                "the {backend} backend does not run the n-gram memory (config.ngram_memory) yet"
            )));
        }
        Ok(())
    }

    /// Refuses `action` on a model a plain stack of blocks cannot describe:
    /// a loop (and so depth routing), window attention or an n-gram memory.
    /// The export formats have no place for them and would drop them.
    pub(crate) fn check_plain_stack(&self, action: &str) -> Result<(), NetworkError> {
        let part = if self.config.looping.is_some() {
            "a loop (config.looping)"
        } else if self.config.attention_window.is_some() {
            "window attention (config.attention_window)"
        } else if self.config.ngram_memory.is_some() {
            "an n-gram memory (config.ngram_memory)"
        } else {
            return Ok(());
        };
        Err(NetworkError::InvalidConfig(format!(
            "a model with {part} cannot {action}"
        )))
    }

    fn check_not_on_device(&self, action: &str) -> Result<(), NetworkError> {
        if self.on_device() {
            return Err(NetworkError::InvalidConfig(format!(
                "a device-resident model cannot {action}; call to_cpu first"
            )));
        }
        Ok(())
    }

    /// Accumulates gradients for every parameter from `dL/dlogits`.
    pub fn backward(
        &mut self,
        cache: &TransformerCache,
        grad_logits: &Matrix,
    ) -> Result<(), NetworkError> {
        self.check_memory(0, None)?;
        self.backward_with(cache, grad_logits, None).map(drop)
    }

    /// [`TransformerLm::backward`] after [`TransformerLm::forward_batch_memory`]:
    /// returns `dL/dmemory`, `[batch * seq_len, token_width]`, for
    /// [`NgramMemory::accumulate`](crate::ngram_memory::NgramMemory::accumulate).
    pub fn backward_memory(
        &mut self,
        cache: &TransformerCache,
        grad_logits: &Matrix,
    ) -> Result<Matrix, NetworkError> {
        if self.config.ngram_memory.is_none() {
            return Err(NetworkError::InvalidConfig(
                "this model has no n-gram memory".into(),
            ));
        }
        self.backward_with(cache, grad_logits, None)
    }

    /// [`TransformerLm::backward`] with `grad_trunk`, a gradient on the last
    /// block's output from outside the main head (the MTP head's), added in.
    fn backward_with(
        &mut self,
        cache: &TransformerCache,
        grad_logits: &Matrix,
        grad_trunk: Option<&Matrix>,
    ) -> Result<Matrix, NetworkError> {
        self.check_not_quantized("be trained")?;
        #[cfg(feature = "cuda")]
        if let Some(device) = &cache.device {
            let context = self
                .device
                .clone()
                .ok_or_else(|| NetworkError::Cuda("the model left the device mid-step".into()))?;
            let grad_memory = crate::gpu_model::backward(self, &context, device, grad_logits)?;
            self.check_device()?;
            return Ok(grad_memory);
        }

        let mut grad_hidden = self.head_backward(&cache.final_output, grad_logits);
        grad_hidden = self.final_norm.backward(&cache.final_input, &grad_hidden);
        if let Some(grad_trunk) = grad_trunk {
            add_into(&mut grad_hidden, grad_trunk);
        }

        if !cache.depth.is_empty() && matches!(self.depth_policy, DepthPolicy::Random(_)) {
            return Err(NetworkError::InvalidConfig(
                "DepthPolicy::Random is for evaluation; train with Threshold, TopK or Fixed".into(),
            ));
        }
        // A looped block's passes all add into the same gradients. Under depth
        // routing the passes are segments of `cache.blocks`, each with a gate.
        let width = self
            .config
            .ngram_memory
            .as_ref()
            .map_or(0, NgramMemoryConfig::token_width);
        let mut grad_memory = Matrix::new(grad_hidden.rows, width);
        let mut end = cache.blocks.len();
        for (pass, depth) in cache.depth.iter().enumerate().rev() {
            grad_hidden = self.blocks_backward(
                cache,
                depth.blocks.end..end,
                grad_hidden,
                &mut grad_memory,
                &[],
            )?;
            grad_hidden = self.depth_backward(cache, pass, grad_hidden, &mut grad_memory)?;
            end = depth.blocks.start;
        }
        grad_hidden = self.blocks_backward(cache, 0..end, grad_hidden, &mut grad_memory, &[])?;
        if cache.depth_training {
            self.move_thresholds(cache);
        }

        self.embedding.backward(cache.batch.ids(), &grad_hidden)?;
        self.check_device()?;
        Ok(grad_memory)
    }

    /// Backward through `cache.blocks[range]`, last first, and the fusions
    /// before them, whose `dL/dmemory` adds into `grad_memory`. The
    /// `read_only` rows of each block's input were the range's own input
    /// (see [`TransformerLm::loop_pass`]): their gradient skips the fusion and
    /// the blocks before, straight to the range's input.
    fn blocks_backward(
        &mut self,
        cache: &TransformerCache,
        range: std::ops::Range<usize>,
        mut grad: Matrix,
        grad_memory: &mut Matrix,
        read_only: &[bool],
    ) -> Result<Matrix, NetworkError> {
        let mut frozen = Matrix::new(0, 0);
        if !read_only.is_empty() {
            frozen = Matrix::new(grad.rows, grad.cols);
        }
        for i in range.rev() {
            grad = self.blocks[cache.schedule[i]].backward(&cache.blocks[i], &grad)?;
            if !read_only.is_empty() {
                add_rows_into(&mut frozen, &mut grad, read_only);
            }
            if let Some(Some((point, fusion))) = cache.fused.get(i) {
                let (grad_hidden, grad_read) = self.memory_fusions[*point].backward(fusion, &grad);
                add_into(grad_memory, &grad_read);
                grad = grad_hidden;
            }
        }
        if !read_only.is_empty() {
            add_into(&mut grad, &frozen);
        }
        Ok(grad)
    }

    /// `dL/dinput` of routed pass `pass` from `dL/doutput`. For an active
    /// token `out = in + g * L(in)`: `dL/dg = <dL/dout, L(in)>`,
    /// `dL/dL = g * dL/dout`, and the identity term passes `dL/dout` on; the
    /// selection is held fixed.
    fn depth_backward(
        &mut self,
        cache: &TransformerCache,
        pass: usize,
        grad_output: Matrix,
        grad_memory: &mut Matrix,
    ) -> Result<Matrix, NetworkError> {
        let depth = &cache.depth[pass];
        if pass == 0 && self.config.direct_first() {
            return self.blocks_backward(
                cache,
                depth.blocks.clone(),
                grad_output,
                grad_memory,
                &depth.read_only,
            );
        }
        let alpha = self.config.mor.as_ref().expect("depth routing").alpha;
        let mut grad_loop = Matrix::new(grad_output.rows, grad_output.cols);
        let mut grad_logits = depth.aux_grad.clone();
        for (row, &active) in depth.active.iter().enumerate() {
            if !active {
                continue;
            }
            let gate = depth.gates[row];
            let upstream = grad_output.row(row);
            let grad_gate = crate::matrix::dot(upstream, depth.output.row(row));
            // g = alpha * s, dg/dlogit = alpha * s * (1 - s) = g * (1 - g / alpha).
            // The weight is g - shift with the shift held fixed.
            grad_logits[row] += grad_gate * gate * (1.0 - gate / alpha);
            for (slot, &g) in grad_loop.row_mut(row).iter_mut().zip(upstream) {
                *slot = (gate - depth.shift) * g;
            }
        }
        let mut grad_input = if depth.blocks.is_empty() {
            Matrix::new(grad_output.rows, grad_output.cols)
        } else {
            let range = depth.blocks.clone();
            self.blocks_backward(cache, range, grad_loop, grad_memory, &depth.read_only)?
        };
        add_into(&mut grad_input, &grad_output);
        let grad_logits = Matrix::from_vec(grad_logits.len(), 1, grad_logits);
        let grad_router = self.depth_routers[pass].backward(&depth.input, &grad_logits);
        add_into(&mut grad_input, &grad_router);
        Ok(grad_input)
    }

    /// Moves each routed pass's threshold to this training batch's quantile:
    /// the quantile itself for the first [`THRESHOLD_WARMUP`] batches, a
    /// running average with `threshold_momentum` after.
    fn move_thresholds(&mut self, cache: &TransformerCache) {
        let quantiles: Vec<Option<f32>> = cache.depth.iter().map(|depth| depth.quantile).collect();
        self.move_thresholds_to(&quantiles);
    }

    /// [`TransformerLm::move_thresholds`] from each pass's batch quantile.
    pub(crate) fn move_thresholds_to(&mut self, quantiles: &[Option<f32>]) {
        let momentum = self
            .config
            .mor
            .as_ref()
            .expect("depth routing")
            .threshold_momentum;
        let warm = self.depth_updates >= THRESHOLD_WARMUP;
        for (pass, quantile) in quantiles.iter().enumerate().skip(1) {
            if let Some(quantile) = *quantile {
                let threshold = &mut self.depth_thresholds[pass - 1];
                *threshold = if warm {
                    momentum * *threshold + (1.0 - momentum) * quantile
                } else {
                    quantile
                };
            }
        }
        if quantiles.iter().any(Option::is_some) {
            self.depth_updates += 1;
        }
    }

    /// Moves every matmul-bound parameter onto a CUDA device and keeps it
    /// there until [`TransformerLm::to_cpu`].
    ///
    /// Training then runs entirely on the device:
    /// [`forward_batch`](TransformerLm::forward_batch) and
    /// [`backward`](TransformerLm::backward) dispatch to
    /// `gpu_model`, which keeps activations in device buffers across
    /// a whole layer and rounds trip to the host only for the token ids, the
    /// logits, `dL/dlogits`, the RMSNorm scales and one routing table per MoE
    /// layer. The norm weights stay host-resident, so they keep using the CPU
    /// optimizer step and cached decode keeps working. Fails closed: no device
    /// means an error, never a silent CPU fallback. A caller who wants a fallback asks
    /// [`accelerator_doctor`](crate::accelerator::accelerator_doctor) first.
    #[cfg(feature = "cuda")]
    pub fn to_cuda(&mut self, device: usize, memory_budget_mib: usize) -> Result<(), NetworkError> {
        self.check_not_quantized("move to a device")?;
        self.check_features()?;
        if self.mtp.is_some() && self.has_lora() {
            return Err(NetworkError::InvalidConfig(
                "the device path does not train an MTP head under LoRA; remove_mtp first".into(),
            ));
        }
        let counts = self.config.parameter_counts();
        // Value, gradient and the two Adam moments, all FP32 - except under a
        // LoRA adapter, where the frozen base carries its value alone and the
        // adapters, which the counts above do not include, are the only things
        // holding the other three.
        let buffers_per_weight = if self.has_lora() { 1 } else { 4 };
        let estimated_mib = (counts.total * 4 * buffers_per_weight).div_ceil(1024 * 1024);
        if memory_budget_mib > 0 && estimated_mib > memory_budget_mib {
            return Err(NetworkError::CudaMemoryBudget {
                estimated_mib,
                budget_mib: memory_budget_mib,
            });
        }

        let context =
            crate::gpu_transformer::GpuContext::with_precision(device, self.mixed_precision)?;
        // Each weight takes its final optimizer state as soon as it lands, so
        // the FP32 moments it drops are reused by the next upload instead of
        // stranding a pool block that a later swap could not trim.
        let muon = matches!(self.optimizer, Optimizer::Muon { .. });
        let eight_bit = self.eight_bit_state;
        let place = |param: &mut crate::param::Param| -> Result<(), NetworkError> {
            param.move_to_cuda(&context)?;
            if let Some(device) = &mut param.device {
                if muon && param.hidden_matrix {
                    // Muon's weights keep one FP32 momentum and no second moment.
                    device.set_momentum_only()?;
                } else if eight_bit {
                    device.configure_8bit(true, param.grad.data.is_empty())?;
                }
            }
            Ok(())
        };
        place(&mut self.embedding.weight)?;
        for block in &mut self.blocks {
            for linear in block.linears_mut() {
                // `params_mut` rather than `weight`, so a LoRA adapter rides
                // onto the device with the projection it adapts.
                for param in linear.params_mut() {
                    place(param)?;
                }
            }
            // Gated DeltaNet's gains, gates and taps live on the device too:
            // its backward pass writes their gradients there.
            if let Mixer::GatedDelta(layer) = &mut block.mixer {
                for param in layer.params_mut() {
                    place(param)?;
                }
            }
        }
        if let Some(head) = &mut self.mtp {
            for linear in head.linears_mut() {
                place(&mut linear.weight)?;
            }
        }
        if let Some(head) = &mut self.lm_head {
            place(&mut head.weight)?;
        }
        crate::cuda_training::release_freed_memory(context.device)?;
        self.device = Some(context);
        Ok(())
    }

    /// Copies every device parameter back and releases the device buffers.
    #[cfg(feature = "cuda")]
    pub fn to_cpu(&mut self) -> Result<(), NetworkError> {
        for param in self.params_mut() {
            param.move_to_cpu()?;
        }
        if let Some(context) = self.device.take() {
            context.check()?;
        }
        Ok(())
    }

    /// Refreshes the host copies of the device parameters, keeping residency.
    ///
    /// Call this before [`TransformerLm::save_json`] or before reading weights
    /// while training on a device: the host values go stale at the first device
    /// optimizer step.
    #[cfg(any(feature = "cuda", feature = "xla"))]
    pub fn sync_from_device(&mut self) -> Result<(), NetworkError> {
        #[cfg(feature = "xla")]
        if let Some(xla) = self.xla.clone() {
            return xla.lock().unwrap().download(self);
        }
        #[cfg(feature = "cuda")]
        for param in self.params_mut() {
            param.sync_from_device()?;
        }
        self.check_device()
    }

    /// Moves training to an XLA device through a PJRT plugin (`libtpu.so`
    /// on a TPU machine, or a CPU or GPU plugin): see [`crate::xla::lm`].
    /// From here on `accumulate_step`, `step_clipped`, `zero_grad` and
    /// `evaluate` run there; call `sync_from_device` before saving.
    #[cfg(feature = "xla")]
    pub fn to_xla(&mut self, plugin: &str) -> Result<String, NetworkError> {
        if self.config.attention_window.is_some() {
            return Err(NetworkError::InvalidConfig(
                "the XLA backend does not cover window attention yet".into(),
            ));
        }
        self.check_not_on_device("move to XLA")?;
        self.check_host_only("XLA")?;
        if self.config.loops_moe() {
            return Err(NetworkError::InvalidConfig(
                "the XLA backend does not run a MoE layer inside the loop (router passes) yet"
                    .into(),
            ));
        }
        let xla = crate::xla::lm::XlaLm::new(plugin, self)?;
        let platform = xla.platform()?;
        self.xla = Some(std::sync::Arc::new(std::sync::Mutex::new(xla)));
        Ok(platform)
    }

    /// Waits for every queued device operation to finish.
    ///
    /// A no-op on the host path. Timing code needs it because the optimizer
    /// step only enqueues launches, so without a barrier its cost lands in
    /// whatever phase is measured next.
    pub fn synchronize(&self) -> Result<(), NetworkError> {
        #[cfg(feature = "cuda")]
        if let Some(context) = &self.device {
            return context.synchronize();
        }
        Ok(())
    }

    /// Whether the matmul-bound parameters currently live on a device.
    pub fn on_device(&self) -> bool {
        #[cfg(feature = "xla")]
        if self.xla.is_some() {
            return true;
        }
        #[cfg(feature = "cuda")]
        {
            self.device.is_some()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    /// Reports the first device failure since the last check.
    ///
    /// Device operations sit inside infallible signatures (`Linear::forward`
    /// returns a `Matrix`), so a failure is recorded and surfaced here, at the
    /// next fallible boundary.
    fn check_device(&self) -> Result<(), NetworkError> {
        #[cfg(feature = "cuda")]
        if let Some(context) = &self.device {
            context.check()?;
        }
        Ok(())
    }

    /// The natural-log probability the model gives each token of `ids` after
    /// the ones before it: `ids.len() - 1` values, the first for `ids[1]`.
    ///
    /// Their sum scores a whole continuation, for ranking candidates or
    /// classifying by the most probable label; minus their mean is the loss
    /// [`evaluate`](TransformerLm::evaluate) reports for this one sequence.
    ///
    /// ```no_run
    /// # use rusting_brain::TransformerLm;
    /// # let model = TransformerLm::load_bin("model.rbw")?;
    /// let score: f32 = model.log_probabilities(&[1, 2, 3, 4])?.iter().sum();
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn log_probabilities(&self, ids: &[u32]) -> Result<Vec<f32>, NetworkError> {
        let (logits, _) = self.forward_batch_with(&TokenBatch::new(&[ids])?, false)?;
        Ok(next_log_probabilities(&logits, ids))
    }

    /// The loss over a batch, without gradients and without a step.
    ///
    /// This is what a held-out split is for: training loss falls whether or not
    /// the model is learning anything general, and the gap between the two is
    /// the only thing that says which.
    ///
    /// NOTE: on a device this materializes the full `[rows, vocab]` logits
    /// on the host, where `train_step_batch` fuses the loss into the head and
    /// never does. Evaluate in batches the size of a training batch, or add a
    /// device loss-only path if that stops being enough.
    pub fn evaluate(&self, batch: &TokenBatch) -> Result<TotalLoss, NetworkError> {
        #[cfg(feature = "xla")]
        if let Some(xla) = &self.xla {
            let lm_loss = xla.lock().unwrap().evaluate(batch)?;
            return Ok(TotalLoss {
                lm_loss,
                auxiliary_loss: 0.0,
                mtp_loss: 0.0,
            });
        }
        let (logits, cache) = self.forward_batch_with(batch, false)?;
        self.loss_of(batch, &logits, &cache)
    }

    fn loss_of(
        &self,
        batch: &TokenBatch,
        logits: &Matrix,
        cache: &TransformerCache,
    ) -> Result<TotalLoss, NetworkError> {
        let mtp_loss = match self.mtp_forward(batch, cache)? {
            Some(pass) => pass.loss,
            None => 0.0,
        };
        Ok(TotalLoss {
            lm_loss: causal_lm_loss_batch(logits, batch)?.loss,
            auxiliary_loss: cache.auxiliary_loss(),
            mtp_loss,
        })
    }

    /// [`TransformerLm::evaluate`] for a model with an n-gram memory.
    pub fn evaluate_memory(
        &self,
        batch: &TokenBatch,
        memory: &Matrix,
    ) -> Result<TotalLoss, NetworkError> {
        let (logits, cache) = self.forward_batch_inner(batch, false, Some(memory))?;
        self.loss_of(batch, &logits, &cache)
    }

    /// [`TransformerLm::log_probabilities`] for a model with an n-gram
    /// memory: `memory` holds the rows of `ids`.
    pub fn log_probabilities_memory(
        &self,
        ids: &[u32],
        memory: &Matrix,
    ) -> Result<Vec<f32>, NetworkError> {
        let (logits, _) =
            self.forward_batch_inner(&TokenBatch::new(&[ids])?, false, Some(memory))?;
        Ok(next_log_probabilities(&logits, ids))
    }

    /// [`TransformerLm::evaluate`] for the next chunk of each stream,
    /// continuing from `carry` (see [`TransformerLm::forward_batch_carried`]).
    /// An inference pass: depth routing reads the thresholds alone and
    /// nothing in the model moves. Returns the states after the chunk.
    pub fn evaluate_carried(
        &self,
        batch: &TokenBatch,
        carry: &[Vec<MixerState>],
        memory: Option<&Matrix>,
    ) -> Result<(TotalLoss, Vec<Vec<MixerState>>), NetworkError> {
        let (logits, cache, states) = self.forward_carried(batch, false, memory, carry)?;
        Ok((self.loss_of(batch, &logits, &cache)?, states))
    }

    /// Forward, loss, backward and one optimizer update over a batch of
    /// sequences.
    ///
    /// The loss is the mean over every predicted position in the batch, so the
    /// gradient is already a batch mean and the optimizer step needs no extra
    /// scaling.
    pub fn train_step<S: AsRef<[u32]>>(
        &mut self,
        sequences: &[S],
    ) -> Result<TotalLoss, NetworkError> {
        self.train_step_batch(&TokenBatch::new(sequences)?)
    }

    /// [`TransformerLm::train_step`] over an already-packed batch, which a
    /// training loop that reuses one batch shape can build once.
    pub fn train_step_batch(&mut self, batch: &TokenBatch) -> Result<TotalLoss, NetworkError> {
        self.run_batch_update(batch, None).map(|pair| pair.0)
    }

    /// One optimizer update with fixed memory features. Returns the loss
    /// and the gradient with respect to the memory input.
    pub fn train_step_batch_memory(
        &mut self,
        batch: &TokenBatch,
        memory: &Matrix,
    ) -> Result<(TotalLoss, Matrix), NetworkError> {
        self.run_batch_update(batch, Some(memory))
    }

    fn run_batch_update(
        &mut self,
        batch: &TokenBatch,
        memory: Option<&Matrix>,
    ) -> Result<(TotalLoss, Matrix), NetworkError> {
        self.zero_grad();
        // A standalone update knows the final scale. Accumulation, clipping
        // and multi-GPU reduction must still produce ordinary gradients.
        #[cfg(feature = "cuda")]
        if let Optimizer::Sgd { learning_rate } = self.optimizer
            && self.device.as_ref().is_some_and(|ctx| ctx.can_fuse_sgd())
        {
            for block in &mut self.blocks {
                let mut params = block.mixer.params_mut();
                if let crate::transformer_block::FeedForward::SwiGlu(ffn) = &mut block.feed_forward
                {
                    params.extend(ffn.params_mut());
                }
                for param in params {
                    if let Some(device) = param.device.as_mut() {
                        device.fused_sgd = Some(learning_rate);
                    }
                }
            }
        }
        let result = match memory {
            Some(mem) => self.accumulate_step_memory(batch, mem),
            None => self
                .accumulate_step(batch)
                .map(|loss| (loss, Matrix::new(0, 0))),
        };
        if result.is_err() {
            self.zero_grad();
            return result;
        }
        self.step(1.0);
        self.check_device()?;
        result
    }

    /// Forward, masked-language-model loss, backward and one optimizer update.
    ///
    /// This is the encoder objective: the batch carries corrupted ids, and the
    /// loss scores the model on the tokens that were corrupted, each from both
    /// sides at once. Build the batch with
    /// [`MaskedBatch::corrupt`](crate::masked_lm::MaskedBatch::corrupt).
    ///
    /// The model must be bidirectional, which is what
    /// [`TransformerBuilder::bidirectional`] makes it: with a causal mask a
    /// masked position reads nothing after itself, so most of the objective's
    /// signal is not there to learn from.
    ///
    /// ```no_run
    /// # use rusting_brain::{MaskedBatch, TransformerLm};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut model = TransformerLm::builder()
    ///     .vocab_size(32_000)
    ///     .bidirectional(true)
    ///     .build()?;
    /// let batch = MaskedBatch::corrupt(&[vec![5u32, 6, 7, 8]], 32_000, 4, 0.15, None)?;
    /// let loss = model.train_step_masked(&batch)?;
    /// println!("{}", loss.lm_loss);
    /// # Ok(())
    /// # }
    /// ```
    pub fn train_step_masked(
        &mut self,
        batch: &crate::masked_lm::MaskedBatch,
    ) -> Result<TotalLoss, NetworkError> {
        self.check_bidirectional()?;
        let (logits, cache) = self.forward_batch(batch.inputs())?;
        let loss = crate::masked_lm::masked_lm_loss(&logits, batch)?;

        self.zero_grad();
        self.backward(&cache, &loss.grad_logits)?;
        self.step(1.0);

        Ok(TotalLoss {
            lm_loss: loss.loss,
            auxiliary_loss: cache.auxiliary_loss(),
            mtp_loss: 0.0,
        })
    }

    /// The masked loss over a batch, without gradients and without a step.
    pub fn evaluate_masked(
        &self,
        batch: &crate::masked_lm::MaskedBatch,
    ) -> Result<TotalLoss, NetworkError> {
        self.check_bidirectional()?;
        let (logits, cache) = self.forward_batch_with(batch.inputs(), false)?;
        Ok(TotalLoss {
            lm_loss: crate::masked_lm::masked_lm_loss(&logits, batch)?.loss,
            auxiliary_loss: cache.auxiliary_loss(),
            mtp_loss: 0.0,
        })
    }

    fn check_bidirectional(&self) -> Result<(), NetworkError> {
        if self.config.causal {
            return Err(NetworkError::InvalidConfig(
                "a masked language-modelling loss needs a bidirectional model: under a causal \
                 mask a masked position reads only the tokens before it, which is the next-token \
                 objective with holes in it. Build the model with `bidirectional(true)`"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Forward and backward over one batch, adding into whatever gradients are
    /// already there.
    ///
    /// Unlike [`TransformerLm::train_step_batch`] this neither zeroes the
    /// gradients first nor steps the optimizer after, which is what lets a
    /// caller build an effective batch larger than the device holds:
    ///
    /// ```ignore
    /// model.zero_grad();
    /// for part in parts {
    ///     model.accumulate_step(part)?;
    /// }
    /// model.step(1.0 / parts.len() as f32);
    /// ```
    ///
    /// The averaging belongs on the step rather than on each backward pass:
    /// Adam normalizes by the gradient's own second moment, so scaling every
    /// accumulation identically would cancel out and change nothing.
    ///
    /// For a dense model this reproduces the gradient of the whole batch
    /// exactly. A mixture-of-experts model's load-balancing loss does not: it
    /// is computed from routing fractions over whatever batch it sees, so four
    /// sequences in two accumulations balance the experts against two
    /// different halves rather than against the whole. The language-modelling
    /// gradient is unaffected; only the auxiliary term shifts.
    pub fn accumulate_step(&mut self, batch: &TokenBatch) -> Result<TotalLoss, NetworkError> {
        self.accumulate_step_with(
            batch,
            None,
            None,
            #[cfg(feature = "cuda")]
            None,
        )
        .map(|(loss, ..)| loss)
    }

    /// [`TransformerLm::accumulate_step`] for a model with an n-gram memory,
    /// reading `memory` (see [`TransformerLm::forward_batch_memory`]);
    /// returns `dL/dmemory` with the loss.
    pub fn accumulate_step_memory(
        &mut self,
        batch: &TokenBatch,
        memory: &Matrix,
    ) -> Result<(TotalLoss, Matrix), NetworkError> {
        self.accumulate_step_with(
            batch,
            Some(memory),
            None,
            #[cfg(feature = "cuda")]
            None,
        )
        .map(|(loss, grad, _)| (loss, grad))
    }

    /// Accumulate one CUDA batch of isolated document fragments. The LM loss
    /// stays a per-batch mean. LM and z gradients use `targets`, the total
    /// number of valid next-token predictions in the entire optimizer update.
    /// Sum these gradients without dividing again by the number of batches.
    /// Only for the dense, no-MTP Spark layout with zero depth auxiliary weight.
    #[cfg(feature = "cuda")]
    pub fn accumulate_spark_fragment(
        &mut self,
        batch: &TokenBatch,
        memory: &Matrix,
        targets: usize,
    ) -> Result<(TotalLoss, Matrix), NetworkError> {
        self.check_not_quantized("be trained")?;
        self.check_length(batch.seq_len(), 0)?;
        self.check_memory(batch.rows(), Some(memory))?;
        if self.config.mtp.is_some()
            || !self.config.moe_layers.is_empty()
            || self.config.mor.as_ref().is_some_and(|c| c.aux_weight != 0.)
            || targets < batch.predicted()
            || targets == 0
        {
            return Err(NetworkError::InvalidConfig(
                "bad fragment configuration".into(),
            ));
        }
        let context = self.device.clone().ok_or_else(|| {
            NetworkError::InvalidConfig("fragment accumulation requires CUDA".into())
        })?;
        let (lm_loss, auxiliary_loss, mtp_loss, grad) = crate::gpu_model::train_step(
            self,
            &context,
            batch,
            false,
            Some(memory),
            None,
            targets,
            None,
        )?;
        self.check_device()?;
        Ok((
            TotalLoss {
                lm_loss,
                auxiliary_loss,
                mtp_loss,
            },
            grad,
        ))
    }

    /// [`TransformerLm::accumulate_step`] for the next chunk of each stream,
    /// continuing from `carry` as [`TransformerLm::forward_batch_carried`]
    /// does. Returns the loss, `dL/dmemory` (empty without a memory) and the
    /// states after the chunk. No gradient reaches `carry`.
    pub fn accumulate_step_carried(
        &mut self,
        batch: &TokenBatch,
        carry: &[Vec<MixerState>],
        memory: Option<&Matrix>,
    ) -> Result<(TotalLoss, Matrix, Vec<Vec<MixerState>>), NetworkError> {
        self.accumulate_step_with(
            batch,
            memory,
            Some(carry),
            #[cfg(feature = "cuda")]
            None,
        )
        .map(|(loss, grad, states)| (loss, grad, states.unwrap_or_default()))
    }

    #[allow(clippy::type_complexity)]
    fn accumulate_step_with(
        &mut self,
        batch: &TokenBatch,
        memory: Option<&Matrix>,
        carry: Option<&[Vec<MixerState>]>,
        #[cfg(feature = "cuda")] prefetch: Option<&mut crate::multi_gpu::pipeline::Window<'_>>,
    ) -> Result<(TotalLoss, Matrix, Option<Vec<Vec<MixerState>>>), NetworkError> {
        self.check_not_quantized("be trained")?;
        if let Some(carry) = carry {
            self.check_carry(batch, carry)?;
        }
        #[cfg(feature = "xla")]
        if let Some(xla) = &self.xla {
            self.check_length(batch.seq_len(), 0)?;
            let (lm_loss, auxiliary_loss) = xla.lock().unwrap().accumulate(batch)?;
            let loss = TotalLoss {
                lm_loss,
                auxiliary_loss,
                mtp_loss: 0.0,
            };
            return Ok((loss, Matrix::new(0, 0), None));
        }
        let due = self.mtp_every <= 1 || self.mtp_calls.is_multiple_of(self.mtp_every);
        self.mtp_calls += 1;
        // On a device the loss is fused into the step, so the `[rows, vocab]`
        // logits stay in device memory and are never materialized in full.
        // See `gpu_model::train_step`.
        #[cfg(feature = "cuda")]
        if let Some(context) = self.device.clone() {
            self.check_memory(batch.rows(), memory)?;
            let mut carry = carry.map(<[_]>::to_vec);
            if carry.is_none() {
                self.check_length(batch.seq_len(), 0)?;
            }
            let (lm_loss, auxiliary_loss, mtp_loss, grad_memory) = crate::gpu_model::train_step(
                self,
                &context,
                batch,
                due,
                memory,
                carry.as_deref_mut(),
                batch.predicted(),
                prefetch,
            )?;
            self.check_device()?;

            let loss = TotalLoss {
                lm_loss,
                auxiliary_loss,
                mtp_loss,
            };
            return Ok((loss, grad_memory, carry));
        }

        let (logits, cache, states) = match carry {
            Some(carry) => {
                let (logits, cache, states) = self.forward_carried(batch, true, memory, carry)?;
                (logits, cache, Some(states))
            }
            None => {
                let (logits, cache) = self.forward_batch_inner(batch, true, memory)?;
                (logits, cache, None)
            }
        };
        let mut loss = causal_lm_loss_batch(&logits, batch)?;
        let z_loss = add_z_loss(&logits, batch, self.z_loss, &mut loss.grad_logits);
        let pass = if due {
            self.mtp_forward(batch, &cache)?
        } else {
            None
        };
        let (mtp_loss, weighted, grad_trunk) = match pass {
            Some(pass) => (pass.loss, pass.weight * pass.loss, self.mtp_backward(pass)?),
            None => (0.0, 0.0, None),
        };
        let grad_memory = self.backward_with(&cache, &loss.grad_logits, grad_trunk.as_ref())?;

        let total = TotalLoss {
            lm_loss: loss.loss,
            auxiliary_loss: cache.auxiliary_loss() + z_loss + weighted,
            mtp_loss,
        };
        Ok((total, grad_memory, states))
    }

    /// Sets the MTP loss weight `lambda`. Does nothing without a head.
    pub fn set_mtp_loss_weight(&mut self, weight: f32) {
        if let Some(mtp) = &mut self.config.mtp {
            mtp.loss_weight = weight;
        }
    }

    /// How many times the looped blocks run from the next forward pass on.
    /// Training draws this per step so the model works at any depth; a decoder
    /// made earlier keeps the count it was made with.
    pub fn set_loop_count(&mut self, count: usize) -> Result<(), NetworkError> {
        if count > MAX_LOOP_COUNT {
            return Err(NetworkError::InvalidConfig(format!(
                "a loop runs at most {MAX_LOOP_COUNT} passes, got {count}"
            )));
        }
        self.config.check_moe_passes(count)?;
        self.config.check_mor_count(count)?;
        match &mut self.config.looping {
            Some(looping) if count > 0 => {
                looping.count = count;
                Ok(())
            }
            _ => Err(NetworkError::InvalidConfig(
                "set_loop_count needs a looped model and a count of at least one".into(),
            )),
        }
    }

    /// Which tokens take each routed loop pass. See [`DepthPolicy`].
    pub fn set_depth_policy(&mut self, policy: DepthPolicy) -> Result<(), NetworkError> {
        let Some(looping) = self.config.looping.filter(|_| self.config.mor.is_some()) else {
            return Err(NetworkError::InvalidConfig(
                "set_depth_policy needs a model with depth routing (config.mor)".into(),
            ));
        };
        if matches!(policy, DepthPolicy::Fixed(_) | DepthPolicy::Random(_))
            && self.config.mor.as_ref().expect("checked above").gate == GateForm::AboveThreshold
        {
            return Err(NetworkError::InvalidConfig(format!(
                "{policy:?} forces depths below the threshold, where GateForm::AboveThreshold \
                 weighs a pass at zero or less; use GateForm::Plain"
            )));
        }
        if let DepthPolicy::Fixed(depth) = policy
            && !(1..=looping.count).contains(&depth)
        {
            return Err(NetworkError::InvalidConfig(format!(
                "DepthPolicy::Fixed({depth}) needs a depth of 1 to the loop count {}",
                looping.count
            )));
        }
        self.depth_policy = policy;
        Ok(())
    }

    pub fn depth_policy(&self) -> DepthPolicy {
        self.depth_policy
    }

    /// The gate threshold of every routed pass after the first.
    pub fn depth_thresholds(&self) -> &[f32] {
        &self.depth_thresholds
    }

    /// Number of logical microbatches incorporated into the running thresholds.
    pub fn depth_updates(&self) -> usize {
        self.depth_updates
    }

    /// Like accumulate_step_memory, with a logical routing microbatch of one
    /// window. All forwards in the update read the same threshold snapshot.
    /// Returns statistics to replay in global window order after reduction.
    pub fn accumulate_window_gradients(
        &mut self,
        batch: &TokenBatch,
        memory: &Matrix,
    ) -> Result<(TotalLoss, Matrix, Vec<f32>), NetworkError> {
        self.window_with(
            batch,
            memory,
            #[cfg(feature = "cuda")]
            None,
        )
    }

    fn window_with(
        &mut self,
        batch: &TokenBatch,
        memory: &Matrix,
        #[cfg(feature = "cuda")] prefetch: Option<&mut crate::multi_gpu::pipeline::Window<'_>>,
    ) -> Result<(TotalLoss, Matrix, Vec<f32>), NetworkError> {
        if self.config.mor.is_none() {
            return self
                .accumulate_step_with(
                    batch,
                    Some(memory),
                    None,
                    #[cfg(feature = "cuda")]
                    prefetch,
                )
                .map(|(loss, g, _)| (loss, g, vec![]));
        }
        if self.depth_thresholds.len() != 1
            || self.depth_policy != DepthPolicy::Threshold
            || self.config.mor.as_ref().unwrap().gate != GateForm::Plain
        {
            return Err(NetworkError::InvalidConfig(
                "window routing requires one plain threshold".into(),
            ));
        }
        self.window_quantiles = Some(std::sync::OnceLock::new());
        let result = self.accumulate_step_with(
            batch,
            Some(memory),
            None,
            #[cfg(feature = "cuda")]
            prefetch,
        );
        let recorded = self.window_quantiles.take().unwrap().into_inner();
        let (loss, grad, _) = result?;
        let quantiles = recorded.ok_or_else(|| {
            NetworkError::InvalidConfig("missing training routing statistics".into())
        })?;
        Ok((loss, grad, quantiles))
    }

    /// Each microbatch contributes its LM mean times n/N during reduction.
    /// Convert each auxiliary mean to those units independently, even with masks.
    pub(crate) fn horizon_factor(&self, d: usize, n: usize, nd: usize) -> f32 {
        if self.horizon_counts.is_empty() {
            return 1.;
        }
        ((self.horizon_counts[0] * nd) as f64 / (self.horizon_counts[d] * n) as f64) as f32
    }

    pub fn accumulate_global_window(
        &mut self,
        batch: &TokenBatch,
        memory: &Matrix,
        counts: &[usize],
    ) -> Result<(TotalLoss, Matrix, Vec<f32>), NetworkError> {
        self.global_window_with(
            batch,
            memory,
            counts,
            #[cfg(feature = "cuda")]
            None,
        )
    }

    pub(crate) fn global_window_with(
        &mut self,
        batch: &TokenBatch,
        memory: &Matrix,
        counts: &[usize],
        #[cfg(feature = "cuda")] prefetch: Option<&mut crate::multi_gpu::pipeline::Window<'_>>,
    ) -> Result<(TotalLoss, Matrix, Vec<f32>), NetworkError> {
        if counts.len() != 1 + self.config.mtp.as_ref().map_or(0, |h| h.depth)
            || (0..counts.len()).any(|d| batch.horizon_count(d) > counts[d])
            || batch.predicted() == 0
        {
            return Err(NetworkError::InvalidConfig(
                "inconsistent prediction counts".into(),
            ));
        }
        self.horizon_counts.extend_from_slice(counts);
        let result = self.window_with(
            batch,
            memory,
            #[cfg(feature = "cuda")]
            prefetch,
        );
        self.horizon_counts.clear();
        result
    }

    /// Commit the ordered statistics returned by accumulate_window_gradients.
    pub fn commit_window_quantiles(&mut self, values: &[f32]) -> Result<(), NetworkError> {
        if !values.is_empty()
            && (self.depth_thresholds.len() != 1 || values.iter().any(|q| !q.is_finite()))
        {
            return Err(NetworkError::InvalidConfig(
                "invalid routing statistics".into(),
            ));
        }
        for &q in values {
            self.move_thresholds_to(&[None, Some(q)]);
        }
        Ok(())
    }

    /// Replaces the gate threshold of every routed pass after the first, for
    /// a model trained under [`DepthPolicy::TopK`] or a probe. Leaves the
    /// warm-up count alone.
    pub fn set_depth_thresholds(&mut self, thresholds: &[f32]) -> Result<(), NetworkError> {
        if thresholds.len() != self.depth_thresholds.len() {
            return Err(NetworkError::InvalidConfig(format!(
                "this model routes {} passes after the first, got {} thresholds",
                self.depth_thresholds.len(),
                thresholds.len()
            )));
        }
        self.depth_thresholds.copy_from_slice(thresholds);
        Ok(())
    }

    /// Runs the MTP head on every `every`-th host training call and skips it
    /// on the others. 0 and 1 run it on every call.
    pub fn set_mtp_every(&mut self, every: usize) {
        self.mtp_every = every;
        self.mtp_calls = 0;
    }

    /// Drops the MTP head and its weights, which serving does not need. A
    /// checkpoint written with a head loads with [`TransformerLm::load_bin`]
    /// and comes out of this as the model built without one.
    pub fn remove_mtp(&mut self) {
        self.config.mtp = None;
        self.mtp = None;
    }

    /// The MTP head's forward and per-depth losses over the trunk's output,
    /// `None` without a head. Each depth's `dL/dlogits` is already scaled by
    /// `lambda / D`.
    fn mtp_forward(
        &self,
        batch: &TokenBatch,
        trunk: &TransformerCache,
    ) -> Result<Option<MtpPass>, NetworkError> {
        let (Some(head), Some(config)) = (&self.mtp, &self.config.mtp) else {
            return Ok(None);
        };
        let scale = config.loss_weight / config.depth as f32;
        let mut hidden = trunk.final_input.clone();
        let mut depths = Vec::new();
        let mut total = 0.0;
        for depth in 1..=config.depth {
            let targets = crate::mtp::targets(batch, depth);
            let predicted = targets.iter().flatten().count();
            // Each depth's targets are a subset of the one before it.
            if predicted == 0 {
                break;
            }
            let ids = crate::mtp::inputs(batch, depth);
            let embedded = self.embedding.forward(&ids)?;
            let (output, cache) = head.forward_train(&hidden, &embedded, batch.layout())?;
            let normed = self.final_norm.forward(&output);
            let mut loss =
                cross_entropy_rows(&self.head_forward(&normed), predicted, |row| targets[row])?;
            let factor = self.horizon_factor(depth, batch.predicted(), predicted);
            total += loss.loss * factor;
            loss.grad_logits
                .data
                .iter_mut()
                .for_each(|g| *g *= scale * factor);
            hidden = output;
            depths.push(MtpDepth {
                ids,
                cache,
                output: hidden.clone(),
                normed,
                grad_logits: loss.grad_logits,
            });
        }
        Ok(Some(MtpPass {
            loss: total / config.depth as f32,
            weight: config.loss_weight,
            depths,
        }))
    }

    /// Backward through every depth of `pass`, last first. Returns the
    /// gradient on the trunk's last block output, `None` if no depth ran.
    fn mtp_backward(&mut self, pass: MtpPass) -> Result<Option<Matrix>, NetworkError> {
        let mut carry: Option<Matrix> = None;
        for depth in pass.depths.into_iter().rev() {
            let grad_normed = self.head_backward(&depth.normed, &depth.grad_logits);
            let mut grad_output = self.final_norm.backward(&depth.output, &grad_normed);
            if let Some(carry) = &carry {
                add_into(&mut grad_output, carry);
            }
            let head = self.mtp.as_mut().expect("a pass implies a head");
            let (grad_hidden, grad_embedded) = head.backward(&depth.cache, &grad_output)?;
            self.embedding.backward(&depth.ids, &grad_embedded)?;
            carry = Some(grad_hidden);
        }
        Ok(carry)
    }

    /// The output projection: the LM head, or the embedding when tied.
    pub(crate) fn head_forward(&self, normed: &Matrix) -> Matrix {
        match &self.lm_head {
            Some(head) => head.forward(normed),
            None => self.embedding.unembed(normed),
        }
    }

    fn head_backward(&mut self, normed: &Matrix, grad_logits: &Matrix) -> Matrix {
        match &mut self.lm_head {
            Some(head) => head.backward(normed, grad_logits),
            // Tied weights: this accumulates into the same gradient buffer the
            // embedding gather writes to, which is the point of tying.
            None => self.embedding.unembed_backward(normed, grad_logits),
        }
    }

    /// [`TransformerLm::accumulate_step`] with a per-token loss mask.
    ///
    /// `mask` holds one flag per token position of `batch`, in the same order
    /// and of the same length as [`TokenBatch::ids`] - `batch.rows()` flags,
    /// padding included. A flag marks its token as a *target*: `false` makes
    /// the position that predicts that token contribute exactly zero to the
    /// loss and zero to the gradient, and the mean is taken over the flagged
    /// positions alone, so no scaling is needed on the caller's side. `None`
    /// is [`TransformerLm::accumulate_step`] exactly.
    ///
    /// Masked tokens still run the forward pass and still condition the
    /// positions that count, which is what supervised fine-tuning needs: for
    /// `<|user|>{instruction}<|assistant|>{response}<|end|>`, flag the
    /// `{response}<|end|>` span and leave the instruction span unflagged, and
    /// the instruction is read as context without being learned.
    ///
    /// A sequence's first token is never a target - nothing precedes it - so
    /// its flag is ignored.
    pub fn accumulate_step_masked(
        &mut self,
        batch: &TokenBatch,
        mask: Option<&[bool]>,
    ) -> Result<TotalLoss, NetworkError> {
        match mask {
            None => self.accumulate_step(batch),
            Some(mask) => self.accumulate_step(&batch.clone().with_loss_mask(mask)?),
        }
    }

    /// Applies the optimizer to every parameter and clears the gradients.
    ///
    /// `scale` divides the accumulated gradient, so a caller that ran several
    /// sequences before stepping passes `1.0 / sequences`.
    pub fn step(&mut self, scale: f32) {
        self.optimizer_step += 1;
        let step = self.optimizer_step;
        let optimizer = self.optimizer.clone();
        crate::optimizers::apply_step(&mut self.params_mut(), &optimizer, step, scale);
    }

    /// [`TransformerLm::step`], returning how far it moved each parameter
    /// relative to its size, `|w_after - w_before| / |w_before|`, in the order
    /// [`TransformerLm::params_mut`] yields them. A frozen or all-zero
    /// parameter reads 0.
    ///
    /// Around `1e-3` is the usual healthy value under Adam. Well above `1e-2`
    /// the step is too large for that layer; far below `1e-4` the layer has
    /// stopped learning.
    ///
    /// NOTE: copies every weight to the host twice and holds a second
    /// copy there, so call it every few hundred steps, not every step. Add a
    /// device-side reduction if it has to run often.
    pub fn step_with_update_ratios(&mut self, scale: f32) -> Result<Vec<f32>, NetworkError> {
        #[cfg(feature = "cuda")]
        self.sync_from_device()?;
        let before: Vec<Matrix> = self
            .params_mut()
            .into_iter()
            .map(|param| param.value.clone())
            .collect();
        self.step(scale);
        #[cfg(feature = "cuda")]
        self.sync_from_device()?;
        Ok(self
            .params_mut()
            .into_iter()
            .zip(&before)
            .map(|(param, before)| {
                let (moved, size) = param.value.data.iter().zip(&before.data).fold(
                    (0.0f64, 0.0f64),
                    |(moved, size), (&after, &before)| {
                        let delta = f64::from(after - before);
                        (
                            moved + delta * delta,
                            size + f64::from(before) * f64::from(before),
                        )
                    },
                );
                if size == 0.0 {
                    0.0
                } else {
                    (moved / size).sqrt() as f32
                }
            })
            .collect())
    }

    /// The L2 norm of the accumulated gradients, over every parameter at once.
    ///
    /// Worth logging on its own: a run that is about to diverge shows it in
    /// this number one or two steps before the loss moves.
    pub fn grad_norm(&mut self) -> Result<f32, NetworkError> {
        crate::optimizers::grad_norm(&mut self.params_mut())
    }

    /// [`TransformerLm::step`] with the gradients clipped to a global norm of
    /// `max_norm` first, and the pre-clip norm returned for logging.
    ///
    /// Clipping is a uniform rescale of every gradient, and `scale` already
    /// multiplies every gradient uniformly, so this folds the clip into that
    /// factor rather than rewriting the gradient buffers.
    ///
    /// A NaN or infinite norm skips the step and clears the gradients, and
    /// the returned norm says so: check `norm.is_finite()` to count skips.
    pub fn step_clipped(&mut self, scale: f32, max_norm: f32) -> Result<f32, NetworkError> {
        let step = self.optimizer_step + 1;
        let optimizer = self.optimizer.clone();
        #[cfg(feature = "xla")]
        if let Some(xla) = &self.xla {
            let norm = xla
                .lock()
                .unwrap()
                .step(&optimizer, step, scale, max_norm)?;
            if norm.is_finite() {
                self.optimizer_step = step;
            }
            return Ok(norm);
        }
        let norm = crate::optimizers::step_clipped(
            &mut self.params_mut(),
            &optimizer,
            step,
            scale,
            max_norm,
        )?;
        // A skipped step does not count, so Adam's bias correction stays in
        // line with the moments it has.
        if norm.is_finite() {
            self.optimizer_step = step;
        }
        Ok(norm)
    }

    pub fn zero_grad(&mut self) {
        #[cfg(feature = "xla")]
        if let Some(xla) = &self.xla {
            xla.lock().unwrap().zero_grad();
            return;
        }
        crate::optimizers::zero_grad(&mut self.params_mut());
    }

    pub fn optimizer_step(&self) -> usize {
        self.optimizer_step
    }

    /// Sets the Adam step counter, for a resume that has weights but no saved
    /// moments: bias correction only matches moments that were accumulated
    /// over the same number of steps, and correcting zero moments as if they
    /// were warmed up makes the first updates several times too large.
    pub fn set_optimizer_step(&mut self, step: usize) {
        self.optimizer_step = step;
    }

    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        let mut params = self.embedding.params_mut();
        for block in &mut self.blocks {
            params.extend(block.params_mut());
        }
        params.extend(self.final_norm.params_mut());
        if let Some(head) = &mut self.lm_head {
            params.extend(head.params_mut());
        }
        // Last, so a model without a head lists its parameters as before.
        if let Some(head) = &mut self.mtp {
            params.extend(head.params_mut());
        }
        params.extend(&mut self.extras);
        for router in &mut self.depth_routers {
            params.extend(router.params_mut());
        }
        for fusion in &mut self.memory_fusions {
            params.extend(fusion.params_mut());
        }
        params
    }

    /// Refuses a quantized model and a quantized LoRA base, which
    /// [`TransformerLm::load_json`] could not read back.
    pub fn save_json<P: AsRef<Path>>(&self, path: P) -> Result<(), NetworkError> {
        self.check_full_precision("be saved as JSON")?;
        let file = std::fs::File::create(path)?;
        let mut writer = std::io::BufWriter::new(file);
        serde_json::to_writer(&mut writer, self)?;
        std::io::Write::flush(&mut writer)?;
        Ok(())
    }

    pub fn load_json<P: AsRef<Path>>(path: P) -> Result<Self, NetworkError> {
        let file = std::fs::File::open(path)?;
        let mut model: Self = serde_json::from_reader(std::io::BufReader::new(file))?;
        model.config.validate()?;
        if model.config.mtp.is_some() != model.mtp.is_some() {
            return Err(NetworkError::InvalidSnapshot(
                "the configuration and the weights disagree on the MTP head".into(),
            ));
        }
        let routers = model.config.depth_routers();
        if model.depth_routers.len() != routers
            || model.depth_thresholds.len() != routers.saturating_sub(1)
            || model.depth_routers.iter().any(|router| {
                (router.out_features(), router.in_features()) != (1, model.config.d_model)
            })
        {
            return Err(NetworkError::InvalidSnapshot(
                "the configuration and the weights disagree on the depth routers".into(),
            ));
        }
        let points = model
            .config
            .ngram_memory
            .as_ref()
            .map_or(0, |memory| memory.fuse_before.len());
        if model.memory_fusions.len() != points {
            return Err(NetworkError::InvalidSnapshot(
                "the configuration and the weights disagree on the n-gram memory fusions".into(),
            ));
        }
        model.check_snapshot_layout()?;
        // What is frozen is not in the snapshot; the adapters are, and the
        // configuration says they are there, which is enough to put the base
        // weights back the way `add_lora` left them.
        if model.has_lora() {
            model.refreeze_for_lora();
        }
        model.mark_hidden_matrices();
        Ok(model)
    }

    /// Refuses a JSON snapshot whose blocks, router passes, extras or fusion
    /// points are not what its configuration builds, so nothing indexes past
    /// them later.
    fn check_snapshot_layout(&self) -> Result<(), NetworkError> {
        let config = &self.config;
        let disagree = |what: &str| {
            Err(NetworkError::InvalidSnapshot(format!(
                "the configuration and the weights disagree on {what}"
            )))
        };
        if self.blocks.len() != config.n_layers {
            return disagree(&format!(
                "the block count ({} blocks, {} layers)",
                self.blocks.len(),
                config.n_layers
            ));
        }
        for (layer, block) in self.blocks.iter().enumerate() {
            if block.mixer.kind() != config.mixer(layer) {
                return disagree(&format!("the mixer of layer {layer}"));
            }
            let moe = match &block.feed_forward {
                FeedForward::Moe(moe) => Some(moe),
                _ => None,
            };
            let fits = match moe {
                Some(moe) => {
                    let wanted = config.moe_config_for(layer);
                    config.is_moe_layer(layer)
                        && moe.config.passes == wanted.passes
                        && moe.router.passes() == wanted.passes
                        && moe.router.num_experts() == wanted.num_experts
                        && moe.experts.len() == wanted.num_experts
                }
                None => !config.is_moe_layer(layer),
            };
            if !fits {
                return disagree(&format!("the feed-forward of layer {layer}"));
            }
        }
        let shapes = config.extra_shapes();
        if self.extras.len() != shapes.len()
            || self
                .extras
                .iter()
                .zip(&shapes)
                .any(|(extra, &[rows, cols])| (extra.value.rows, extra.value.cols) != (rows, cols))
        {
            return disagree("the architecture additions (config.features)");
        }
        if let Some(memory) = &config.ngram_memory {
            let (d_model, width) = (config.d_model, memory.token_width());
            let fits = self.memory_fusions.iter().all(|fusion| {
                [&fusion.key, &fusion.value]
                    .iter()
                    .all(|linear| (linear.out_features(), linear.in_features()) == (d_model, width))
                    && [&fusion.key_bias, &fusion.value_bias]
                        .iter()
                        .all(|bias| (bias.value.rows, bias.value.cols) == (1, d_model))
            });
            if !fits {
                return disagree("the n-gram memory fusion shapes");
            }
        }
        Ok(())
    }

    /// Overrides the precision chosen at build time.
    ///
    /// A snapshot records what a model is, not how to run it, so a model
    /// restored by [`TransformerLm::load_json`] always comes back in full
    /// precision. A resumed training run that wants reduced precision has to
    /// say so again, before `TransformerLm::to_cuda`.
    pub fn set_mixed_precision(&mut self, mixed_precision: bool) {
        self.mixed_precision = mixed_precision;
    }

    /// Overrides the z-loss weight chosen at build time. See
    /// [`TransformerBuilder::z_loss`]; a restored model comes back with none.
    pub fn set_z_loss(&mut self, weight: f32) {
        self.z_loss = weight;
    }

    /// Hands the state buffers a precision swap just freed back to the driver.
    /// The device pool otherwise keeps them, and the FP32 Adam moments
    /// `to_cuda` allocated (4.3 GiB at the Kaze shape) would stay reserved
    /// next to their 8-bit replacements.
    #[cfg(feature = "cuda")]
    fn release_freed_device_memory(&self) -> Result<(), NetworkError> {
        match &self.device {
            Some(context) => crate::cuda_training::release_freed_memory(context.device),
            None => Ok(()),
        }
    }

    /// Holds the Adam moments of every trainable weight on the device at one
    /// byte each instead of four, or puts them back in FP32. The moments
    /// carry over either way.
    ///
    /// Each block of 256 values keeps its largest magnitude and every value as
    /// one of 256 logarithmically spaced levels of it, the scheme of
    /// bitsandbytes' block-wise 8-bit Adam. A weight then costs 10 bytes on
    /// the device to train instead of 16. Only Adam reads 8-bit state: a Lion
    /// step on it fails.
    ///
    /// Device state. Call it before `TransformerLm::to_cuda` to upload each
    /// weight's moments as 8-bit straight away, which keeps the FP32 moments
    /// from ever filling the card; called on a model already there it
    /// converts in place and hands the freed blocks back to the driver.
    /// `TransformerLm::to_cpu` brings the moments back as FP32.
    pub fn set_8bit_optimizer_state(&mut self, enabled: bool) -> Result<(), NetworkError> {
        #[cfg(feature = "cuda")]
        {
            self.eight_bit_state = enabled;
            for param in self.params_mut() {
                param.set_8bit_moments(enabled)?;
            }
            self.release_freed_device_memory()?;
        }
        #[cfg(not(feature = "cuda"))]
        let _ = enabled;
        Ok(())
    }

    /// Holds the Muon momentum of every hidden matrix on the device as BF16,
    /// two bytes a weight instead of four, or puts it back in FP32. The
    /// momentum carries over either way. The step widens it to FP32 for
    /// `B <- mu * B + G` and Newton-Schulz and narrows it on store; the
    /// AdamW group is untouched, so this combines with
    /// [`TransformerLm::set_8bit_optimizer_state`].
    ///
    /// Saved optimizer state is FP32 regardless, so a file written with BF16
    /// momentum loads into a model without it and the other way round.
    ///
    /// Call it after `TransformerLm::to_cuda` on a model built with
    /// [`Optimizer::Muon`]; anything else is an error.
    pub fn set_bf16_muon_momentum(&mut self, enabled: bool) -> Result<(), NetworkError> {
        if !matches!(self.optimizer, Optimizer::Muon { .. }) {
            return Err(NetworkError::InvalidConfig(
                "BF16 Muon momentum needs a model built with Optimizer::Muon".into(),
            ));
        }
        if !self.on_device() {
            return Err(NetworkError::InvalidConfig(
                "BF16 Muon momentum is device state: call it after to_cuda".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            for param in self.params_mut() {
                if param.hidden_matrix {
                    param.set_bf16_momentum(enabled)?;
                }
            }
            self.release_freed_device_memory()?;
        }
        #[cfg(not(feature = "cuda"))]
        let _ = enabled;
        Ok(())
    }

    /// One factor per layer on both of that layer's residual branches, which
    /// then compute `x + scale * F(norm(x))`. No factors puts every layer
    /// back at one.
    ///
    /// The hook for Progressive Residual Warmup (ProRes, arXiv 2603.05369),
    /// whose schedule `min(t / (T * l), 1)` for layer `l` of `1..=L` at step
    /// `t` is the caller's to compute and set before each step. Host and
    /// device both read it, training and decoding alike, and a layer at one
    /// costs what it did without it. Run state, like
    /// [`TransformerLm::set_checkpoint`]: a restored model comes back with
    /// every layer at one.
    pub fn set_residual_scales(&mut self, scales: &[f32]) -> Result<(), NetworkError> {
        if !scales.is_empty() && scales.len() != self.blocks.len() {
            return Err(NetworkError::InvalidInput {
                expected: self.blocks.len(),
                actual: scales.len(),
            });
        }
        if let Some(scale) = scales.iter().find(|scale| !scale.is_finite()) {
            return Err(NetworkError::InvalidSnapshot(format!(
                "a residual scale has to be finite, got {scale}"
            )));
        }
        for (index, block) in self.blocks.iter_mut().enumerate() {
            block.residual_scale = scales.get(index).copied().unwrap_or(1.0);
        }
        Ok(())
    }

    /// Overrides the checkpointed blocks chosen at build time. See
    /// [`TransformerBuilder::checkpoint`]; a restored model comes back with
    /// none.
    pub fn set_checkpoint(&mut self, blocks: impl IntoIterator<Item = usize>) {
        self.checkpoint = checkpoint_flags(blocks);
    }

    /// Makes decoders of a model on a device read every block projection
    /// (attention, feed-forwards, routers and experts) and the output head as
    /// int8, one byte per weight and a scale per row (the scheme of
    /// [`TransformerLm::quantize`]), instead of FP32 or, under mixed
    /// precision, BF16. Takes effect for decoders made afterwards.
    ///
    /// A device decode step reads every weight once, so it is bound by memory
    /// bandwidth. The stored weights are untouched: training, saving and
    /// decoders made with this off still see full precision. The int8 copies
    /// live as long as a decoder and come on top of the model's own weights.
    /// Host decoders ignore it; [`TransformerLm::quantize`] is the host route.
    ///
    /// On the default model this is about 19% more tokens per second for one
    /// sequence and about 12% fewer for a batch of 16, where the int8 kernel
    /// does not yet beat cuBLAS on BF16 weights.
    pub fn set_int8_decode(&mut self, int8: bool) {
        self.int8_decode = int8;
    }

    /// Writes the optimizer state to `path` as `RBOPT002`, in the order
    /// [`TransformerLm::params_mut`] yields them: both Adam moments, or the
    /// momentum alone for a weight [`Optimizer::Muon`] orthogonalizes, or
    /// nothing for a frozen weight.
    ///
    /// The JSON snapshot holds weights alone: the moments triple its size and
    /// nothing that only runs the model ever reads them. A run that stops and
    /// resumes does need them. Without them Adam restarts from zero while the
    /// step counter carries on, so bias correction no longer compensates and
    /// the first updates after the resume are several times larger than the
    /// ones the run was taking before it stopped.
    ///
    /// Call this after `TransformerLm::to_cuda` on a device-resident model:
    /// the device owns the moments, and they are read back here.
    pub fn save_optimizer_state<P: AsRef<Path>>(&mut self, path: P) -> Result<(), NetworkError> {
        let file = std::fs::File::create(path)?;
        let mut writer = std::io::BufWriter::new(file);
        let step = self.optimizer_step as u64;
        let muon = matches!(self.optimizer, Optimizer::Muon { .. });
        let params = self.params_mut();
        writer.write_all(OPTIMIZER_STATE_MAGIC)?;
        writer.write_all(&(params.len() as u64).to_le_bytes())?;
        writer.write_all(&step.to_le_bytes())?;
        for param in params {
            let tag = match (param.is_frozen(), muon && param.hidden_matrix) {
                (true, _) => STATE_NONE,
                (false, true) => STATE_MUON,
                (false, false) => STATE_ADAM,
            };
            writer.write_all(&[tag])?;
            if tag == STATE_NONE {
                continue;
            }
            let (first, second) = param.moments()?;
            writer.write_all(&(first.rows as u64).to_le_bytes())?;
            writer.write_all(&(first.cols as u64).to_le_bytes())?;
            write_f32s(&mut writer, &first.data)?;
            if tag == STATE_ADAM {
                write_f32s(&mut writer, &second.data)?;
            }
        }
        writer.flush()?;
        Ok(())
    }

    /// Restores the moments and step counter written by
    /// [`TransformerLm::save_optimizer_state`].
    ///
    /// Loading on the host before `TransformerLm::to_cuda` transfers the
    /// restored moments with the weights. On an already resident model,
    /// `Param::set_moments` uploads them directly. An 8-bit device optimizer
    /// quantizes the restored FP32 values in either case.
    pub fn load_optimizer_state<P: AsRef<Path>>(&mut self, path: P) -> Result<(), NetworkError> {
        let file = std::fs::File::open(path)?;
        let mut reader = std::io::BufReader::new(file);
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        let tagged = match &magic {
            OPTIMIZER_STATE_MAGIC => true,
            OPTIMIZER_STATE_MAGIC_V1 => false,
            _ => {
                return Err(NetworkError::InvalidSnapshot(
                    "not a RustingBrain optimizer state file".into(),
                ));
            }
        };
        let mut word = [0u8; 8];
        reader.read_exact(&mut word)?;
        let count = u64::from_le_bytes(word) as usize;
        reader.read_exact(&mut word)?;
        let step = u64::from_le_bytes(word) as usize;
        let params = self.params_mut();
        if count != params.len() {
            return Err(NetworkError::InvalidSnapshot(format!(
                "optimizer state holds {count} parameters, this model has {}",
                params.len()
            )));
        }
        for param in params {
            let tag = match tagged {
                true => {
                    let mut tag = [0u8];
                    reader.read_exact(&mut tag)?;
                    tag[0]
                }
                false => STATE_ADAM,
            };
            if tag == STATE_NONE {
                continue;
            }
            if tag != STATE_ADAM && tag != STATE_MUON {
                return Err(NetworkError::InvalidSnapshot(format!(
                    "optimizer state has an unknown parameter tag {tag}"
                )));
            }
            reader.read_exact(&mut word)?;
            let rows = u64::from_le_bytes(word) as usize;
            reader.read_exact(&mut word)?;
            let cols = u64::from_le_bytes(word) as usize;
            // A frozen parameter released its moments, so it wrote a 0x0
            // placeholder (RBOPT001) and expects one back.
            let (expected_rows, expected_cols) = if param.is_frozen() {
                (0, 0)
            } else {
                (param.value.rows, param.value.cols)
            };
            if rows != expected_rows || cols != expected_cols {
                return Err(NetworkError::InvalidSnapshot(format!(
                    "optimizer state has a {rows}x{cols} parameter where the model has {expected_rows}x{expected_cols}"
                )));
            }
            let stored = if tag == STATE_ADAM { 2 } else { 1 };
            let mut bytes = vec![0u8; rows * cols * 4];
            let mut moments = [Matrix::new(rows, cols), Matrix::new(rows, cols)];
            for matrix in &mut moments[..stored] {
                reader.read_exact(&mut bytes)?;
                for (slot, chunk) in matrix.data.iter_mut().zip(bytes.as_chunks::<4>().0) {
                    *slot = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
            }
            let [first, second] = moments;
            param.set_moments(first, second)?;
        }
        self.optimizer_step = step;
        Ok(())
    }

    /// Writes weights in a binary snapshot: raw f32, or int8 with a per-row
    /// scale.
    ///
    /// JSON spends about 13 bytes on every weight, because a shortest
    /// round-trip `f32` prints as roughly a dozen characters plus a comma, so a
    /// 50M-parameter model lands near 670 MB. The same weights are 4 bytes each
    /// as raw `f32` and 1 byte each as [`Precision::Q8`], which is 200 MB and
    /// 50 MB for that model.
    ///
    /// The header holds the configuration and optimizer as JSON, so
    /// [`TransformerLm::load_bin`] rebuilds the module tree before it reads any
    /// weights and does not need a matching model to load into.
    /// Writes the model out as an ONNX graph for another runtime to serve.
    ///
    /// The graph takes `seq_len` token ids as `int64` under the name `ids` and
    /// returns `[seq_len, vocab_size]` logits. Both the rotary tables and the
    /// causal mask are baked in at that length, so a model that has to serve
    /// several lengths is exported once per length. Weights are written as
    /// `f32` whatever [`Precision`] a checkpoint would use.
    ///
    /// What it does not cover:
    ///
    /// - Mixture-of-experts layers. Routing is data-dependent control flow
    ///   rather than a graph of tensor ops, and exporting one silently as a
    ///   dense layer would be a different model.
    /// - An attached LoRA adapter. Call
    ///   [`merge_lora`](TransformerLm::merge_lora) first, which folds it into
    ///   the weights the export writes.
    /// - A quantized or device-resident model, as everywhere else.
    ///
    /// There is no KV cache in the graph: it is a prefill, so a runtime
    /// generating from it re-reads the whole prefix per token. Export is a
    /// serving seam for scoring and short prompts, not a fast decode loop.
    ///
    /// ```no_run
    /// # use rusting_brain::TransformerLm;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let model = TransformerLm::load_bin("model.rbw")?;
    /// model.save_onnx("model.onnx", 128)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn save_onnx<P: AsRef<Path>>(&self, path: P, seq_len: usize) -> Result<(), NetworkError> {
        self.check_full_precision("be exported to ONNX")?;
        self.check_attention_mixers("be exported to ONNX")?;
        self.check_plain_stack("be exported to ONNX")?;
        self.check_not_on_device("be exported to ONNX")?;
        if self.has_lora() {
            return Err(NetworkError::InvalidConfig(
                "an adapted model cannot be exported to ONNX; call merge_lora first".into(),
            ));
        }
        self.check_length(seq_len, 0)?;
        crate::onnx_export::export_transformer(self, seq_len, path)
    }

    pub fn save_bin<P: AsRef<Path>>(
        &mut self,
        path: P,
        precision: Precision,
    ) -> Result<(), NetworkError> {
        self.check_full_precision("be saved")?;
        if precision == Precision::Fp8 {
            return Err(NetworkError::InvalidConfig(
                "a language model saves as F32, BF16 or Q8, not FP8".into(),
            ));
        }
        if precision == Precision::Q8 {
            self.check_attention_mixers("be saved as Q8")?;
        }
        #[cfg(feature = "cuda")]
        self.sync_from_device()?;
        let header = serde_json::to_vec(&BinHeader {
            config: self.config.clone(),
            optimizer: self.optimizer.clone(),
            optimizer_step: self.optimizer_step as u64,
            precision,
            depth_thresholds: self.depth_thresholds.clone(),
            depth_updates: self.depth_updates as u64,
        })?;

        let file = std::fs::File::create(path)?;
        let mut writer = std::io::BufWriter::new(file);
        writer.write_all(WEIGHTS_MAGIC)?;
        writer.write_all(&(header.len() as u64).to_le_bytes())?;
        writer.write_all(&header)?;

        let params = self.params_mut();
        writer.write_all(&(params.len() as u64).to_le_bytes())?;
        for param in params {
            let value = &param.value;
            writer.write_all(&(value.rows as u64).to_le_bytes())?;
            writer.write_all(&(value.cols as u64).to_le_bytes())?;
            match precision {
                Precision::F32 => write_f32s(&mut writer, &value.data)?,
                Precision::Bf16 => {
                    let bytes: Vec<u8> = value
                        .data
                        .iter()
                        .flat_map(|&v| crate::safetensors::to_bf16(v).to_le_bytes())
                        .collect();
                    writer.write_all(&bytes)?;
                }
                Precision::Q8 => {
                    for row in value.data.chunks(value.cols.max(1)) {
                        let absmax = row.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
                        let scale = absmax / 127.0;
                        writer.write_all(&scale.to_le_bytes())?;
                        let quantized: Vec<u8> =
                            row.iter().map(|v| quantize(*v, scale) as u8).collect();
                        writer.write_all(&quantized)?;
                    }
                }
                Precision::Fp8 => unreachable!("refused above"),
            }
        }
        writer.flush()?;
        Ok(())
    }

    /// Rebuilds the model written by [`TransformerLm::save_bin`].
    ///
    /// A [`Precision::Q8`] file restores dequantized `f32` weights: the model
    /// runs in full precision, it is only the file that is small. Rounding to
    /// 255 levels per row costs about 0.4% relative error on each weight, which
    /// inference absorbs and a resumed training run does not, so keep
    /// [`Precision::F32`] for checkpoints you intend to train from.
    pub fn load_bin<P: AsRef<Path>>(path: P) -> Result<Self, NetworkError> {
        let file = std::fs::File::open(path)?;
        let file_length = file.metadata()?.len();
        let mut reader = std::io::BufReader::new(file);

        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        if &magic != WEIGHTS_MAGIC {
            return Err(NetworkError::InvalidSnapshot(
                "not a RustingBrain weight file".into(),
            ));
        }
        let mut word = [0u8; 8];
        reader.read_exact(&mut word)?;
        let header_length = u64::from_le_bytes(word);
        if header_length > file_length {
            return Err(NetworkError::InvalidSnapshot(format!(
                "weight file header claims {header_length} bytes, the file has {file_length}"
            )));
        }
        let mut header = vec![0u8; header_length as usize];
        reader.read_exact(&mut header)?;
        let header: BinHeader = serde_json::from_slice(&header)?;
        header.config.validate()?;
        // Building the model allocates what the header asks for, so check the
        // file can hold it first: every weight takes at least one byte.
        let needed = weights_needed(&header.config);
        // Attention layers share one table of `head_dim` channels; each MLA
        // layer builds its own of `rope_dim`.
        let mla_rope = header.config.mla.as_ref().map_or(0, |mla| mla.rope_dim) as u128;
        let mtp_mla = header
            .config
            .mtp
            .as_ref()
            .is_some_and(|mtp| mtp.mixer == MixerKind::Mla) as u128;
        let rope_table = (header.config.max_seq_len as u128).saturating_mul(
            (header.config.head_dim as u128).saturating_add(
                (header.config.mla_layers() as u128 + mtp_mla).saturating_mul(mla_rope),
            ),
        );
        // An adapter of rank r on an m x n weight holds r * (m + n) values,
        // at most twice the weight when r <= min(m, n), which the file bounds.
        let config = &header.config;
        let smallest = [
            config.d_model,
            config.n_heads.saturating_mul(config.head_dim),
            config.n_kv_heads.saturating_mul(config.head_dim),
            if config.moe_layers.is_empty() {
                config.d_ff
            } else {
                config.d_ff.min(config.moe_d_ff)
            },
        ]
        .into_iter()
        .min()
        .unwrap_or(0);
        let lora_too_big = config.lora.is_some_and(|lora| lora.rank > smallest);
        if needed > file_length as u128 || rope_table > 1 << 28 || lora_too_big {
            return Err(NetworkError::InvalidSnapshot(format!(
                "weight file header describes a model that does not fit in its {file_length} bytes"
            )));
        }

        let mut model = Self::from_builder(TransformerBuilder {
            config: header.config,
            optimizer: header.optimizer,
            seed: Some(0),
            ..TransformerBuilder::new()
        })?;
        model.optimizer_step = header.optimizer_step as usize;
        if header.depth_thresholds.len() != model.depth_thresholds.len() {
            return Err(NetworkError::InvalidSnapshot(format!(
                "weight file holds {} depth thresholds, this configuration routes {}",
                header.depth_thresholds.len(),
                model.depth_thresholds.len()
            )));
        }
        model.depth_thresholds = header.depth_thresholds;
        model.depth_updates = header.depth_updates as usize;

        reader.read_exact(&mut word)?;
        let count = u64::from_le_bytes(word) as usize;
        let params = model.params_mut();
        if count != params.len() {
            return Err(NetworkError::InvalidSnapshot(format!(
                "weight file holds {count} parameters, this configuration builds {}",
                params.len()
            )));
        }

        for param in params {
            reader.read_exact(&mut word)?;
            let rows = u64::from_le_bytes(word) as usize;
            reader.read_exact(&mut word)?;
            let cols = u64::from_le_bytes(word) as usize;
            if rows != param.value.rows || cols != param.value.cols {
                return Err(NetworkError::InvalidSnapshot(format!(
                    "weight file has a {rows}x{cols} parameter where the model has {}x{}",
                    param.value.rows, param.value.cols
                )));
            }
            match header.precision {
                Precision::F32 => {
                    let mut bytes = vec![0u8; rows * cols * 4];
                    reader.read_exact(&mut bytes)?;
                    for (slot, chunk) in param.value.data.iter_mut().zip(bytes.as_chunks::<4>().0) {
                        *slot = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    }
                }
                Precision::Bf16 => {
                    let mut bytes = vec![0u8; rows * cols * 2];
                    reader.read_exact(&mut bytes)?;
                    for (slot, chunk) in param.value.data.iter_mut().zip(bytes.as_chunks::<2>().0) {
                        *slot = f32::from_bits((u16::from_le_bytes(*chunk) as u32) << 16);
                    }
                }
                Precision::Q8 => {
                    let mut scale_bytes = [0u8; 4];
                    let mut row_bytes = vec![0u8; cols];
                    for row in param.value.data.chunks_mut(cols.max(1)) {
                        reader.read_exact(&mut scale_bytes)?;
                        let scale = f32::from_le_bytes(scale_bytes);
                        reader.read_exact(&mut row_bytes)?;
                        for (slot, byte) in row.iter_mut().zip(&row_bytes) {
                            *slot = *byte as i8 as f32 * scale;
                        }
                    }
                }
                Precision::Fp8 => {
                    return Err(NetworkError::InvalidConfig(
                        "this file says FP8, which save_bin never writes".into(),
                    ));
                }
            }
        }
        Ok(model)
    }

    /// The host and CUDA passes do not run [`LmFeatures`] yet.
    fn check_features(&self) -> Result<(), NetworkError> {
        #[cfg(feature = "xla")]
        if self.xla.is_some() {
            return Ok(());
        }
        if self.config.features != LmFeatures::default() {
            return Err(NetworkError::InvalidConfig(
                "this model's architecture additions (config.features) run on XLA only".into(),
            ));
        }
        Ok(())
    }

    fn check_length(&self, new_tokens: usize, already_cached: usize) -> Result<(), NetworkError> {
        self.check_features()?;
        let length = new_tokens + already_cached;
        if length > self.config.max_seq_len {
            return Err(NetworkError::SequenceTooLong {
                length,
                max_seq_len: self.config.max_seq_len,
            });
        }
        if new_tokens == 0 {
            return Err(NetworkError::EmptyDataset);
        }
        Ok(())
    }
}

/// [`TransformerConfig::parameter_counts`]'s total, in arithmetic a corrupt
/// configuration cannot overflow and without a loop over its layers.
fn weights_needed(config: &TransformerConfig) -> u128 {
    let [
        vocab,
        d_model,
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        d_ff,
        moe_d_ff,
        num_experts,
    ] = [
        config.vocab_size,
        config.d_model,
        config.n_layers,
        config.n_heads,
        config.n_kv_heads,
        config.head_dim,
        config.d_ff,
        config.moe_d_ff,
        config.num_experts,
    ]
    .map(|value| value as u128);
    let mut moe_layers = config.moe_layers.clone();
    moe_layers.sort_unstable();
    moe_layers.dedup();
    let moe_count = moe_layers.len() as u128;

    let product = |values: &[u128]| values.iter().fold(1u128, |acc, v| acc.saturating_mul(*v));
    let attention = product(&[2, d_model, n_heads, head_dim])
        .saturating_add(product(&[2, d_model, n_kv_heads, head_dim]))
        .saturating_add(2 * d_model);
    let mla_count = config.mla_layers() as u128;
    let gated_count = config
        .mixers
        .iter()
        .filter(|&&kind| kind == MixerKind::GatedDelta)
        .count() as u128;
    let gated = config
        .gated_delta
        .as_ref()
        .map_or(0, |gated| gated.weights(d_model));
    let mla = config.mla.as_ref().map_or(0, |mla| {
        let [heads, content, rope, value, rank] = [
            mla.n_heads,
            mla.content_dim,
            mla.rope_dim,
            mla.value_dim,
            mla.kv_rank,
        ]
        .map(|value| value as u128);
        product(&[d_model, heads, content.saturating_add(rope)])
            .saturating_add(product(&[d_model, rank.saturating_add(rope)]))
            .saturating_add(product(&[rank, heads, content.saturating_add(value)]))
            .saturating_add(product(&[heads, value, d_model]))
            .saturating_add(rank)
            .saturating_add(2 * d_model)
    });
    let expert = product(&[3, d_model, moe_d_ff]);
    let moe = product(&[num_experts, expert])
        .saturating_add(product(&[num_experts, d_model]))
        .saturating_add(if config.shared_expert { expert } else { 0 });
    let dense = product(&[3, d_model, d_ff]);
    let mtp = config.mtp.as_ref().map_or(0, |mtp| {
        let mixer = if mtp.mixer == MixerKind::Mla {
            mla
        } else {
            attention
        };
        product(&[2, d_model, d_model])
            .saturating_add(2 * d_model)
            .saturating_add(mixer)
            .saturating_add(dense)
    });
    // The 6.1 parts: the routers of a looped MoE layer's later passes, the
    // depth routers, the n-gram memory's fusion points, and the XLA-only
    // extras (closed form: `extra_shapes` loops over the layers).
    let looped_moe = moe_layers
        .iter()
        .filter(|&&layer| config.in_loop(layer))
        .count() as u128;
    let later_routers = product(&[
        looped_moe,
        (config.moe_passes as u128).saturating_sub(1),
        num_experts,
        d_model,
    ]);
    let depth_routers = product(&[config.depth_routers() as u128, d_model]);
    let fusions = config.ngram_memory.as_ref().map_or(0, |memory| {
        let token_width = product(&[
            memory.orders.len() as u128,
            memory.heads as u128,
            memory.width as u128,
        ]);
        let point = product(&[2, product(&[token_width, d_model]).saturating_add(d_model)])
            .saturating_add(2 * d_model);
        product(&[memory.fuse_before.len() as u128, point])
    });
    let features = &config.features;
    let per_layer = if features.qk_norm { 2 * head_dim } else { 0 }.saturating_add(match features
        .attention_gate
    {
        Some(AttentionGate::Head) => product(&[n_heads, d_model]),
        Some(AttentionGate::Element) => product(&[n_heads, head_dim, d_model]),
        None => 0,
    });
    let extras = product(&[n_layers, per_layer])
        .saturating_add(if features.value_residual {
            n_layers.saturating_sub(1)
        } else {
            0
        })
        .saturating_add(features.ngram.as_ref().map_or(0, |ngram| {
            product(&[ngram.orders.len() as u128, ngram.buckets as u128, d_model])
        }));
    product(&[vocab, d_model])
        .saturating_add(later_routers)
        .saturating_add(depth_routers)
        .saturating_add(fusions)
        .saturating_add(extras)
        .saturating_add(mtp)
        .saturating_add(product(&[
            n_layers.saturating_sub(mla_count.saturating_add(gated_count)),
            attention,
        ]))
        .saturating_add(product(&[mla_count, mla]))
        .saturating_add(product(&[gated_count, gated]))
        .saturating_add(product(&[moe_count, moe]))
        .saturating_add(product(&[n_layers.saturating_sub(moe_count), dense]))
}

/// One MTP forward over a batch, kept for its backward.
struct MtpPass {
    /// Mean cross-entropy over the depths, unweighted.
    loss: f32,
    weight: f32,
    depths: Vec<MtpDepth>,
}

struct MtpDepth {
    ids: Vec<u32>,
    cache: MtpCache,
    /// `h^k`, before the shared final norm.
    output: Matrix,
    normed: Matrix,
    grad_logits: Matrix,
}

fn add_into(target: &mut Matrix, addend: &Matrix) {
    for (target, addend) in target.data.iter_mut().zip(&addend.data) {
        *target += addend;
    }
}

#[cfg(test)]
thread_local! {
    /// Token rows the cached forward ran through blocks, for the decode tests.
    static BLOCK_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Token rows the cached forward wrote into a loop block's mixer state
    /// without running the block (`ExitedRows::Visible`).
    static WRITE_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A decoding session: the KV caches, the ids that filled them, and the logits
/// for whatever comes next. Built by [`TransformerLm::decoder`].
pub struct Decoder<'a> {
    model: &'a TransformerLm,
    /// The n-gram memory a model with one reads.
    memory: Option<&'a crate::ngram_memory::NgramMemory>,
    /// Under depth routing, tokens run per depth: `depths[d]` stopped after
    /// `d + 1` passes.
    depths: Vec<usize>,
    caches: Vec<MixerState>,
    history: Vec<u32>,
    logits: Option<Matrix>,
    /// Sampled but not yet run through the model. The forward pass for a token
    /// is only needed to produce the token after it, so deferring it means a
    /// session that stops decoding never pays for one, and a session that fills
    /// `max_seq_len` exactly does not overflow its caches on the way out.
    pending: Option<u32>,
    /// The caches on the device, for a model that lives there; `caches` then
    /// stays empty.
    #[cfg(feature = "cuda")]
    device: Option<crate::gpu_model::DeviceKv>,
}

impl<'a> Decoder<'a> {
    /// An independent copy of the session, history and caches included. A
    /// prefix every request shares, such as a system prompt or a few-shot
    /// preamble, is prefilled once and each request continues a fork:
    ///
    /// ```no_run
    /// # use rusting_brain::{Sampler, TransformerLm};
    /// # let model = TransformerLm::load_bin("model.rbw")?;
    /// # let mut sampler = Sampler::greedy();
    /// let mut preamble = model.decoder();
    /// preamble.feed(&[1, 2, 3, 4])?;
    /// let mut request = preamble.fork()?;
    /// request.feed(&[5, 6])?;
    /// let id = request.next(&mut sampler)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// On a device the copy takes as much memory as the original's caches
    /// and shares its packed weights.
    pub fn fork(&self) -> Result<Decoder<'a>, NetworkError> {
        Ok(Decoder {
            model: self.model,
            memory: self.memory,
            depths: self.depths.clone(),
            caches: self.caches.clone(),
            history: self.history.clone(),
            logits: self.logits.clone(),
            pending: self.pending,
            #[cfg(feature = "cuda")]
            device: self.device.as_ref().map(|kv| kv.fork()).transpose()?,
        })
    }

    /// Appends `ids` to the session: a prompt, or the next turn of a
    /// conversation. Only these tokens are read, not the ones before them.
    pub fn feed(&mut self, ids: &[u32]) -> Result<(), NetworkError> {
        self.catch_up()?;
        if ids.is_empty() {
            return Ok(());
        }
        self.logits = Some(self.run(ids, 1)?);
        self.history.extend_from_slice(ids);
        Ok(())
    }

    /// Samples the next token and appends it to the session.
    pub fn next(&mut self, sampler: &mut crate::sampling::Sampler) -> Result<u32, NetworkError> {
        self.catch_up()?;
        let logits = self.logits.as_ref().ok_or_else(|| {
            NetworkError::InvalidConfig("decoding needs a prompt fed in first".into())
        })?;

        let next = sampler.pick(logits.row(logits.rows - 1), &self.history);
        self.history.push(next);
        self.pending = Some(next);
        Ok(next)
    }

    /// The next token's logits, for choices [`Sampler`] does not make:
    /// constrained output, a logit bias, log-probabilities. Append the chosen
    /// id with [`push`](Decoder::push):
    ///
    /// ```no_run
    /// # use rusting_brain::TransformerLm;
    /// # let model = TransformerLm::load_bin("model.rbw")?;
    /// # let allowed = [7u32, 9, 12];
    /// let mut decoder = model.decoder();
    /// decoder.feed(&[1, 2, 3])?;
    /// let logits = decoder.logits()?;
    /// let id = *allowed.iter().max_by(|a, b| {
    ///     logits[**a as usize].total_cmp(&logits[**b as usize])
    /// }).unwrap();
    /// decoder.push(id)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// [`Sampler`]: crate::Sampler
    pub fn logits(&mut self) -> Result<&[f32], NetworkError> {
        self.catch_up()?;
        let logits = self.logits.as_ref().ok_or_else(|| {
            NetworkError::InvalidConfig("decoding needs a prompt fed in first".into())
        })?;
        Ok(logits.row(logits.rows - 1))
    }

    /// Appends `id` as if [`next`](Decoder::next) had sampled it, deferring
    /// its forward pass the same way.
    pub fn push(&mut self, id: u32) -> Result<(), NetworkError> {
        self.catch_up()?;
        self.history.push(id);
        self.pending = Some(id);
        Ok(())
    }

    /// [`next`](Decoder::next), also returning the distribution it drew from.
    fn propose(
        &mut self,
        sampler: &mut crate::sampling::Sampler,
    ) -> Result<(u32, Vec<f32>), NetworkError> {
        self.catch_up()?;
        let logits = self.logits.as_ref().ok_or_else(|| {
            NetworkError::InvalidConfig("decoding needs a prompt fed in first".into())
        })?;
        let q = sampler.probabilities(logits.row(logits.rows - 1), &self.history);
        let next = sampler.draw(&q);
        self.history.push(next);
        self.pending = Some(next);
        Ok((next, q))
    }

    /// Every id the session has seen, prompts and generated tokens alike.
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    /// Under depth routing, the tokens run per depth: entry `d` counts those
    /// that stopped after `d + 1` loop passes (a token run again after a
    /// rewrite counts again). Empty for a model without depth routing.
    pub fn depth_counts(&self) -> &[usize] {
        &self.depths
    }

    fn catch_up(&mut self) -> Result<(), NetworkError> {
        if let Some(id) = self.pending.take() {
            self.logits = Some(self.run(&[id], 1)?);
        }
        Ok(())
    }

    /// Positions the caches hold, which trail the history by any pending id.
    fn cached(&self) -> usize {
        #[cfg(feature = "cuda")]
        if self.model.device.is_some() {
            return self
                .device
                .as_ref()
                .map_or(0, crate::gpu_model::DeviceKv::len);
        }
        self.caches.first().map_or(0, MixerState::len)
    }

    /// Keeps the first `keep` ids of the history, appends `ids` and leaves the
    /// last of them pending, as [`next`](Decoder::next) would. Ids the caches
    /// already hold are not run again.
    pub(crate) fn rewrite(&mut self, keep: usize, ids: &[u32]) -> Result<(), NetworkError> {
        self.pending = None;
        let mut cached = self.cached().min(keep);
        #[cfg(feature = "cuda")]
        let device_rigid = self
            .device
            .as_ref()
            .is_some_and(|kv| !kv.can_truncate() || !kv.keeps(cached));
        #[cfg(not(feature = "cuda"))]
        let device_rigid = false;
        if cached < self.cached()
            && (device_rigid || !self.caches.iter().all(MixerState::can_truncate))
        {
            // A recurrent state cannot drop positions: re-prefill from the start.
            cached = 0;
        }
        for cache in &mut self.caches {
            cache.truncate(cached);
        }
        #[cfg(feature = "cuda")]
        if let Some(kv) = &mut self.device {
            kv.truncate(cached);
        }
        let mut tail = self.history[cached..keep].to_vec();
        tail.extend_from_slice(ids);
        self.history.truncate(cached);
        if let Some((&last, rest)) = tail.split_last() {
            self.feed(rest)?;
            self.history.push(last);
            self.pending = Some(last);
        }
        Ok(())
    }

    /// Runs the pending id and then `ids`, returning the logits of every row:
    /// row `i` predicts the id after the `i`-th one run.
    fn score(&mut self, ids: &[u32]) -> Result<Matrix, NetworkError> {
        let mut run: Vec<u32> = self.pending.take().into_iter().collect();
        run.extend_from_slice(ids);
        let logits = self.run(&run, run.len())?;
        self.history.extend_from_slice(ids);
        Ok(logits)
    }

    /// The host returns every row's logits; a device only the last
    /// `positions`.
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    fn run(&mut self, ids: &[u32], positions: usize) -> Result<Matrix, NetworkError> {
        if let Some(memory) = self.memory {
            self.model.check_ngram_memory(memory)?;
        }
        let memory = self.memory.map(|memory| {
            let (mut rows, mut read) = (Vec::new(), Matrix::new(0, 0));
            memory.rows_for(ids, &self.history[..self.cached()], &mut rows);
            memory.gather(&rows, &mut read);
            read
        });
        let depths = Some(&mut self.depths[..]);
        #[cfg(feature = "cuda")]
        if let Some(context) = &self.model.device {
            if self.device.is_none() {
                self.device = Some(crate::gpu_model::DeviceKv::new(self.model, context, 1)?);
            }
            let kv = self.device.as_mut().expect("allocated above");
            self.model.check_length(ids.len(), kv.len())?;
            let valid = vec![1; ids.len()];
            let logits = crate::gpu_model::decode(
                self.model,
                context,
                ids,
                kv,
                positions,
                &valid,
                memory.as_ref(),
                depths,
            )?;
            self.model.check_device()?;
            return Ok(logits);
        }
        Ok(self
            .model
            .forward_cached_inner(ids, &mut self.caches, memory.as_ref(), depths)?
            .0)
    }
}

/// A [`Decoder`] for several sequences at once. Built by
/// [`TransformerLm::batch_decoder`].
pub struct BatchDecoder<'a> {
    model: &'a TransformerLm,
    /// One set of caches per sequence on the host; empty sets on a device.
    caches: Vec<Vec<MixerState>>,
    histories: Vec<Vec<u32>>,
    /// `[sequences, vocab_size]`: each sequence's next-token logits.
    logits: Option<Matrix>,
    /// Sampled but not yet run, as [`Decoder`] defers it.
    pending: Option<Vec<u32>>,
    #[cfg(feature = "cuda")]
    device: Option<crate::gpu_model::DeviceKv>,
}

impl BatchDecoder<'_> {
    /// Appends `ids[s]` to sequence `s`. The prompts, the first tokens fed,
    /// may differ in length; after them every call feeds every sequence the
    /// same number of tokens.
    ///
    /// On a device, a shorter prompt is padded on the left to the longest,
    /// with the padding masked out of attention. Rotary positions are
    /// relative, so its logits are what it would get decoded alone, up to
    /// rounding; but the padding still takes cache positions, so every
    /// sequence's `max_seq_len` budget is spent at the longest one's rate.
    /// Padding later in the history would change the distance from earlier
    /// tokens, which is why only the prompts may be uneven.
    pub fn feed(&mut self, ids: &[&[u32]]) -> Result<(), NetworkError> {
        if ids.len() != self.histories.len() {
            return Err(NetworkError::InvalidConfig(format!(
                "expected tokens for {} sequences, got {}",
                self.histories.len(),
                ids.len()
            )));
        }
        let length = ids.iter().map(|sequence| sequence.len()).max().unwrap_or(0);
        if length > 0 && ids.iter().any(|sequence| sequence.is_empty()) {
            return Err(NetworkError::InvalidConfig(
                "a batch decoder feeds every sequence at least one token, or none".into(),
            ));
        }
        let prompted = self.histories.iter().any(|history| !history.is_empty());
        if prompted && ids.iter().any(|sequence| sequence.len() != length) {
            return Err(NetworkError::InvalidConfig(
                "only the prompts of a batch decoder may differ in length".into(),
            ));
        }
        self.catch_up()?;
        if length == 0 {
            return Ok(());
        }
        self.logits = Some(self.run(ids)?);
        for (history, sequence) in self.histories.iter_mut().zip(ids) {
            history.extend_from_slice(sequence);
        }
        Ok(())
    }

    /// Samples the next token of every sequence and appends it.
    pub fn next(
        &mut self,
        sampler: &mut crate::sampling::Sampler,
    ) -> Result<Vec<u32>, NetworkError> {
        self.catch_up()?;
        let logits = self.logits.as_ref().ok_or_else(|| {
            NetworkError::InvalidConfig("decoding needs a prompt fed in first".into())
        })?;
        let next: Vec<u32> = self
            .histories
            .iter_mut()
            .enumerate()
            .map(|(sequence, history)| {
                let id = sampler.pick(logits.row(sequence), history);
                history.push(id);
                id
            })
            .collect();
        self.pending = Some(next.clone());
        Ok(next)
    }

    /// Sequence `sequence`'s next-token logits, as [`Decoder::logits`] gives
    /// them. Panics past the last sequence.
    pub fn logits(&mut self, sequence: usize) -> Result<&[f32], NetworkError> {
        self.catch_up()?;
        let logits = self.logits.as_ref().ok_or_else(|| {
            NetworkError::InvalidConfig("decoding needs a prompt fed in first".into())
        })?;
        Ok(logits.row(sequence))
    }

    /// Appends `ids[s]` to sequence `s` as if [`next`](BatchDecoder::next)
    /// had sampled them.
    pub fn push(&mut self, ids: &[u32]) -> Result<(), NetworkError> {
        if ids.len() != self.histories.len() {
            return Err(NetworkError::InvalidConfig(format!(
                "expected one id for each of {} sequences, got {}",
                self.histories.len(),
                ids.len()
            )));
        }
        self.catch_up()?;
        for (history, &id) in self.histories.iter_mut().zip(ids) {
            history.push(id);
        }
        self.pending = Some(ids.to_vec());
        Ok(())
    }

    /// Every id sequence `sequence` has seen. Panics past the last sequence.
    pub fn history(&self, sequence: usize) -> &[u32] {
        &self.histories[sequence]
    }

    fn catch_up(&mut self) -> Result<(), NetworkError> {
        if let Some(ids) = self.pending.take() {
            let ids: Vec<[u32; 1]> = ids.into_iter().map(|id| [id]).collect();
            let ids: Vec<&[u32]> = ids.iter().map(|id| &id[..]).collect();
            self.logits = Some(self.run(&ids)?);
        }
        Ok(())
    }

    fn run(&mut self, ids: &[&[u32]]) -> Result<Matrix, NetworkError> {
        #[cfg(feature = "cuda")]
        if let Some(context) = &self.model.device {
            if self.device.is_none() {
                self.device = Some(crate::gpu_model::DeviceKv::new(
                    self.model,
                    context,
                    ids.len(),
                )?);
            }
            let kv = self.device.as_mut().expect("allocated above");
            let length = ids.iter().map(|sequence| sequence.len()).max().unwrap_or(0);
            self.model.check_length(length, kv.len())?;
            // Position-major, the order the device cache keeps its rows in,
            // with the shorter sequences padded on the left.
            let (interleaved, valid): (Vec<u32>, Vec<i32>) = (0..length)
                .flat_map(|position| {
                    ids.iter().map(move |sequence| {
                        match position.checked_sub(length - sequence.len()) {
                            Some(index) => (sequence[index], 1),
                            None => (0, 0),
                        }
                    })
                })
                .unzip();
            let logits = crate::gpu_model::decode(
                self.model,
                context,
                &interleaved,
                kv,
                1,
                &valid,
                None,
                None,
            )?;
            self.model.check_device()?;
            return Ok(logits);
        }
        // NOTE: the host runs the sequences one after another; batch the
        // rows through `forward_cached` if host throughput ever matters.
        let mut data = Vec::new();
        for (sequence, caches) in ids.iter().zip(&mut self.caches) {
            let logits = self.model.forward_cached(sequence, caches)?;
            data.extend_from_slice(logits.row(logits.rows - 1));
        }
        Ok(Matrix::from_vec(ids.len(), data.len() / ids.len(), data))
    }
}

/// `log P(ids[row + 1] | ids[..=row])` for every row but the last.
fn next_log_probabilities(logits: &Matrix, ids: &[u32]) -> Vec<f32> {
    ids.windows(2)
        .enumerate()
        .map(|(row, pair)| {
            let logits = logits.row(row);
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let log_sum = max + logits.iter().map(|l| (l - max).exp()).sum::<f32>().ln();
            logits[pair[1] as usize] - log_sum
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference configuration for Kaze-T-v0.2.
    #[test]
    fn kaze_parameter_counts_match_the_plan() {
        let builder = TransformerLm::builder()
            .vocab_size(49_152)
            .d_model(1024)
            .n_layers(16)
            .mixers((0..16).map(|layer| match layer % 2 {
                0 => MixerKind::GatedDelta,
                _ => MixerKind::Mla,
            }))
            .gated_delta(GatedDeltaConfig::default())
            .mla(MlaConfig::kaze())
            .d_ff(4096)
            .moe_d_ff(640)
            .experts(16, 4)
            .moe_layers(3..16)
            // The section 2 shape has none; the builder's default does.
            .shared_expert(false)
            .tie_embeddings(true)
            .max_seq_len(8192);
        let counts = builder.parameter_counts();
        assert_eq!(counts.total, 566_596_736);
        assert_eq!(counts.active, 259_888_256);
        let counts = builder
            .mtp(crate::mtp::MtpConfig::new(2, MixerKind::Mla, 0.3))
            .parameter_counts();
        assert_eq!(counts.total, 584_099_200);
        assert_eq!(counts.active, 277_390_720);
    }
    use crate::causal_lm_loss::causal_lm_loss;
    use crate::sampling::Sampler;

    #[test]
    fn accumulating_two_half_batches_sums_the_half_gradients() {
        let ids: [&[u32]; 4] = [
            &[1, 2, 3, 4],
            &[5, 6, 7, 8],
            &[9, 10, 11, 12],
            &[13, 14, 15, 16],
        ];

        // Dense: a mixture-of-experts model's load-balancing loss is computed
        // from routing fractions over whatever batch it sees, so it is not
        // linear in the batch and splitting one changes it. See
        // `accumulate_step`'s note.
        let dense = || tiny().moe_layers(0..0).seed(3);

        // One backward over all four sequences: a mean over four.
        let mut whole = dense().build().unwrap();
        whole.zero_grad();
        whole
            .accumulate_step(&TokenBatch::new(&ids).unwrap())
            .unwrap();
        let whole_grads: Vec<Vec<f32>> = whole
            .params_mut()
            .iter()
            .map(|param| param.grad.data.clone())
            .collect();

        // Two backwards over two sequences each, nothing cleared between them.
        // Each contributes a mean over two, so the sum is twice the mean over
        // four -- which is exactly what `step(1.0 / parts)` divides back out.
        let mut split = dense().build().unwrap();
        split.zero_grad();
        split
            .accumulate_step(&TokenBatch::new(&ids[..2]).unwrap())
            .unwrap();
        split
            .accumulate_step(&TokenBatch::new(&ids[2..]).unwrap())
            .unwrap();
        let split_grads: Vec<Vec<f32>> = split
            .params_mut()
            .iter()
            .map(|param| param.grad.data.clone())
            .collect();

        assert_eq!(whole_grads.len(), split_grads.len());
        let mut compared = 0usize;
        for (whole_param, split_param) in whole_grads.iter().zip(&split_grads) {
            for (whole_grad, split_grad) in whole_param.iter().zip(split_param) {
                let tolerance = 1e-5 + 1e-3 * whole_grad.abs();
                assert!(
                    (split_grad - 2.0 * whole_grad).abs() < tolerance,
                    "accumulated {split_grad} against twice the whole-batch {whole_grad}"
                );
                compared += 1;
            }
        }
        assert!(compared > 1000, "only {compared} gradients compared");
    }

    #[test]
    fn a_loss_mask_zeroes_the_masked_positions_gradient() {
        let ids: [&[u32]; 2] = [&[1, 2, 3, 4], &[5, 6, 7, 8]];
        let batch = TokenBatch::new(&ids).unwrap();
        let grads = |model: &mut TransformerLm| -> Vec<Vec<f32>> {
            model
                .params_mut()
                .iter()
                .map(|param| param.grad.data.clone())
                .collect()
        };

        // A mask that flags every token is the unmasked step exactly.
        let mut plain = tiny().seed(3).build().unwrap();
        plain.zero_grad();
        plain.accumulate_step(&batch).unwrap();
        let mut flagged = tiny().seed(3).build().unwrap();
        flagged.zero_grad();
        flagged
            .accumulate_step_masked(&batch, Some(&[true; 8]))
            .unwrap();
        assert_eq!(grads(&mut plain), grads(&mut flagged));

        // Masking the first half of every sequence leaves a different
        // gradient, but one that is still finite and non-zero: the masked
        // tokens went through the forward pass as context.
        let mut masked = tiny().seed(3).build().unwrap();
        masked.zero_grad();
        let mask = [false, false, true, true, false, false, true, true];
        masked.accumulate_step_masked(&batch, Some(&mask)).unwrap();
        let masked_grads = grads(&mut masked);
        let plain_grads = grads(&mut plain);

        assert_ne!(masked_grads, plain_grads);
        let total: f32 = masked_grads.iter().flatten().map(|g| g.abs()).sum();
        assert!(total.is_finite() && total > 0.0, "gradient was {total}");
    }

    #[test]
    fn a_loss_mask_that_covers_the_wrong_number_of_tokens_is_rejected() {
        let batch = TokenBatch::new(&[[1u32, 2, 3, 4]]).unwrap();
        let mut model = tiny().seed(3).build().unwrap();

        assert!(
            model
                .accumulate_step_masked(&batch, Some(&[true; 3]))
                .is_err()
        );
    }

    #[test]
    fn accumulating_without_zeroing_keeps_adding() {
        let ids: [&[u32]; 2] = [&[1, 2, 3, 4], &[5, 6, 7, 8]];
        let batch = TokenBatch::new(&ids).unwrap();

        let mut model = tiny().seed(3).build().unwrap();
        model.zero_grad();
        model.accumulate_step(&batch).unwrap();
        let once = model.params_mut()[0].grad.data.clone();

        model.accumulate_step(&batch).unwrap();
        let twice = model.params_mut()[0].grad.data.clone();

        for (single, double) in once.iter().zip(&twice) {
            assert!(
                (double - 2.0 * single).abs() < 1e-5 + 1e-3 * single.abs(),
                "second accumulation gave {double}, not twice {single}"
            );
        }
    }

    #[test]
    fn grad_norm_matches_the_flattened_gradient() {
        let mut model = tiny().build().unwrap();
        model.zero_grad();
        model
            .accumulate_step(&TokenBatch::new(&[[1u32, 2, 3, 4]]).unwrap())
            .unwrap();

        let expected: f64 = model
            .params_mut()
            .iter()
            .flat_map(|param| param.grad.data.iter())
            .map(|&g| f64::from(g) * f64::from(g))
            .sum();

        let norm = model.grad_norm().unwrap();
        assert!(norm > 0.0);
        assert!((norm - expected.sqrt() as f32).abs() < 1e-5, "{norm}");
    }

    /// A poisoned gradient must not reach the weights or the step counter.
    #[test]
    fn a_non_finite_gradient_skips_the_step() {
        let mut model = tiny().build().unwrap();
        model.zero_grad();
        model
            .accumulate_step(&TokenBatch::new(&[[1u32, 2, 3, 4]]).unwrap())
            .unwrap();
        let before = model.blocks[0].attention().query.weight.value.clone();
        model.blocks[0].attention_mut().query.weight.grad.data[0] = f32::NAN;

        assert!(model.step_clipped(1.0, 1.0).unwrap().is_nan());
        assert_eq!(model.blocks[0].attention().query.weight.value, before);
        assert_eq!(model.optimizer_step(), 0);
        assert_eq!(model.grad_norm().unwrap(), 0.0);
    }

    /// Under SGD a step moves each weight by `rate * grad`, so the ratio is
    /// `rate * |grad| / |w|` exactly, and the step itself is an ordinary one.
    #[test]
    fn update_ratios_measure_the_step_taken() {
        let batch = TokenBatch::new(&[[1u32, 2, 3, 4]]).unwrap();
        let mut model = tiny().optimizer(Optimizer::sgd(0.1)).build().unwrap();
        model.zero_grad();
        model.accumulate_step(&batch).unwrap();
        let mut plain = model.clone();
        let expected: Vec<f32> = model
            .params_mut()
            .into_iter()
            .map(|param| {
                let norm = |data: &[f32]| data.iter().map(|v| v * v).sum::<f32>().sqrt();
                0.1 * norm(&param.grad.data) / norm(&param.value.data)
            })
            .collect();

        let ratios = model.step_with_update_ratios(1.0).unwrap();
        plain.step(1.0);

        assert_eq!(model, plain);
        assert_eq!(ratios.len(), expected.len());
        for (ratio, expected) in ratios.iter().zip(&expected) {
            assert!(
                (ratio - expected).abs() <= 1e-4 * expected.max(1e-3),
                "{ratio} vs {expected}"
            );
        }
        assert!(ratios.iter().any(|&ratio| ratio > 0.0));
    }

    /// Clipping to a norm the gradients already sit under must leave the step
    /// byte for byte identical to an unclipped one, and clipping to half the
    /// norm must move the weights exactly half as far as clipping to the full
    /// norm does.
    #[test]
    fn clipping_rescales_the_step_it_takes() {
        let batch = TokenBatch::new(&[[1u32, 2, 3, 4]]).unwrap();
        let stepped = |max_norm: Option<f32>| {
            let mut model = tiny().optimizer(Optimizer::sgd(0.1)).build().unwrap();
            let before = model.blocks[0].attention().query.weight.value.clone();
            model.zero_grad();
            model.accumulate_step(&batch).unwrap();
            let norm = match max_norm {
                Some(max_norm) => model.step_clipped(1.0, max_norm).unwrap(),
                None => {
                    let norm = model.grad_norm().unwrap();
                    model.step(1.0);
                    norm
                }
            };
            let after = &model.blocks[0].attention().query.weight.value;
            let delta: Vec<f32> = after
                .data
                .iter()
                .zip(&before.data)
                .map(|(after, before)| after - before)
                .collect();
            (norm, delta)
        };

        let (norm, unclipped) = stepped(None);
        assert!(norm > 0.0);
        assert_eq!(stepped(Some(norm * 2.0)).1, unclipped);

        let (_, half) = stepped(Some(norm / 2.0));
        for (half, unclipped) in half.iter().zip(&unclipped) {
            assert!((half - unclipped / 2.0).abs() < 1e-6, "{half} {unclipped}");
        }
    }

    /// Fake quantization has to be the *same* rounding `quantize` performs,
    /// or a run trained under it optimizes for arithmetic the checkpoint will
    /// never do. Both models see the same batch, so the two losses agree to
    /// within summation order.
    #[test]
    fn a_fake_quantized_forward_matches_the_quantized_model() {
        let batch = TokenBatch::new(&[[1u32, 2, 3, 4, 5, 6]]).unwrap();
        let mut aware = tiny().build().unwrap();
        let mut rounded = aware.clone();

        aware.quantization_aware(true).unwrap();
        assert!(aware.is_quantization_aware());
        rounded.quantize().unwrap();

        let aware_loss = aware.evaluate(&batch).unwrap().total();
        let rounded_loss = rounded.evaluate(&batch).unwrap().total();
        assert!(
            (aware_loss - rounded_loss).abs() < 1e-4,
            "{aware_loss} against {rounded_loss}"
        );

        // And it is reversible, unlike `quantize`.
        aware.quantization_aware(false).unwrap();
        assert!(!aware.is_quantization_aware());
        assert!((aware.evaluate(&batch).unwrap().total() - aware_loss).abs() > 1e-6);
    }

    /// Rounding has a derivative of zero almost everywhere, so a backward
    /// pass that differentiated it would learn nothing. The straight-through
    /// estimator is what keeps the gradients flowing, and the weights that
    /// move are the full precision ones, not the grid.
    #[test]
    fn a_fake_quantized_weight_still_trains_in_full_precision() {
        let batch = TokenBatch::new(&[[1u32, 2, 3, 4, 5, 6]]).unwrap();
        let mut model = tiny().optimizer(Optimizer::sgd(0.05)).build().unwrap();
        model.quantization_aware(true).unwrap();

        let before = model.blocks[0].attention().query.weight.value.clone();
        model.zero_grad();
        model.accumulate_step(&batch).unwrap();
        assert!(model.grad_norm().unwrap() > 0.0);
        model.step(1.0);

        let after = &model.blocks[0].attention().query.weight.value;
        assert_ne!(after.data, before.data);
        // A step smaller than the grid it is rounded onto still lands
        // somewhere new: the stored weight never touches the grid.
        let step = after.data.iter().fold(0.0f32, |acc, v| acc.max(v.abs())) / 127.0;
        let moved = after
            .data
            .iter()
            .zip(&before.data)
            .map(|(after, before)| (after - before).abs())
            .fold(0.0f32, f32::max);
        assert!(
            moved > 0.0 && moved < step,
            "moved {moved}, grid step {step}"
        );
    }

    #[test]
    fn a_quantized_model_still_generates_and_refuses_to_train() {
        let mut model = tiny().build().unwrap();
        let before = model
            .generate(&[1, 2, 3], 4, &mut Sampler::greedy())
            .unwrap();

        assert!(model.quantize().unwrap() > 0);
        assert!(model.is_quantized());

        // Rounded weights are close enough that a three-layer toy model picks
        // the same greedy tokens; what matters here is that it runs at all.
        let after = model
            .generate(&[1, 2, 3], 4, &mut Sampler::greedy())
            .unwrap();
        assert_eq!(before.len(), after.len());

        // One-way: the `f32` weights are gone, so anything that would write
        // them out or update them has to say so rather than produce rounded
        // nonsense.
        assert!(model.train_step(&[[1u32, 2, 3]]).is_err());
        assert!(model.save_bin("/dev/null", Precision::F32).is_err());
    }

    /// A 4-bit model against a float model holding the same rounded weights:
    /// the block projections on the 4-bit grid, the embedding and the
    /// untied head on the int8 one. Only the storage differs, so the logits
    /// agree to rounding.
    #[test]
    fn a_4bit_model_matches_a_float_model_on_the_same_grid_and_refuses_to_train() {
        use crate::quantized::{Codebook, Quantized};
        let base = tiny().tie_embeddings(false).build().unwrap();
        let mut reference = base.clone();
        let mut quantized = base;
        assert!(quantized.quantize_4bit(Codebook::Nf4).unwrap() > 0);
        for block in &mut reference.blocks {
            for linear in block.linears_mut() {
                let value = &mut linear.weight.value;
                *value = Quantized::from_matrix_4bit(value, Codebook::Nf4).dequantize();
            }
        }
        for weight in [
            &mut reference.embedding.weight,
            &mut reference.lm_head.as_mut().unwrap().weight,
        ] {
            weight.value = Quantized::from_matrix(&weight.value).dequantize();
        }
        let ids: Vec<u32> = (0..12).map(|i| (i * 5 % 24) as u32).collect();
        let mut expected = reference.decoder();
        let mut actual = quantized.decoder();
        expected.feed(&ids).unwrap();
        actual.feed(&ids).unwrap();
        let (expected, actual) = (expected.logits.unwrap(), actual.logits.unwrap());
        for (got, want) in actual.data.iter().zip(&expected.data) {
            assert!((got - want).abs() < 1e-4, "{got} vs {want}");
        }
        assert!(quantized.train_step(&[[1u32, 2, 3]]).is_err());
        assert!(quantized.save_bin("/dev/null", Precision::Q8).is_err());
    }

    fn tiny() -> TransformerBuilder {
        TransformerLm::builder()
            .vocab_size(24)
            .d_model(16)
            .n_layers(3)
            .heads(4, 2, 4)
            .d_ff(32)
            .moe_d_ff(12)
            .experts(4, 2)
            .moe_layers([1, 2])
            .shared_expert(true)
            .max_seq_len(32)
            .seed(1234)
    }

    /// A device decoder against the host one, logits after every call: a
    /// prompt, single tokens, then a second multi-token turn, which is the
    /// case where the causal mask has to start past the cached positions.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_device_decoder_matches_the_host_decoder_or_skips_without_device() {
        match crate::cuda_training::cuda_doctor(0, 8192) {
            Ok(_) => {}
            Err(NetworkError::Cuda(message))
                if message.contains("NO_DEVICE") || message.contains("no CUDA-capable device") =>
            {
                crate::cuda_training::skip_without_cuda();
                return;
            }
            Err(error) => panic!("CUDA is present but the CUDA doctor failed: {error}"),
        }
        // BF16 decode lands within about 1.3e-3 of the host here; an attention
        // output off by half shows up near 4e-2.
        for (mixed, tolerance) in [(false, 1e-3), (true, 5e-3)] {
            let cpu = tiny().mixed_precision(mixed).build().unwrap();
            let mut gpu = cpu.clone();
            gpu.to_cuda(0, 8192).unwrap();
            let mut host = cpu.decoder();
            let mut device = gpu.decoder();
            let turns: [&[u32]; 5] = [&[3, 8, 1, 5], &[7], &[2], &[9, 4, 11], &[6]];
            for (turn, ids) in turns.iter().enumerate() {
                host.feed(ids).unwrap();
                device.feed(ids).unwrap();
                let host_logits = host.logits.as_ref().unwrap();
                let host_last = host_logits.row(host_logits.rows - 1);
                let device_logits = device.logits.as_ref().unwrap();
                for (index, (d, h)) in device_logits.data.iter().zip(host_last).enumerate() {
                    assert!(
                        (d - h).abs() <= tolerance,
                        "mixed {mixed}, turn {turn}, logit {index}: {d} on the device vs {h}"
                    );
                }
            }
        }
    }

    /// An int8 device decoder against a host model whose projections and head
    /// went through [`Param::quantize`], the same rounding. The 20-token prompt
    /// takes the dequantize-and-cuBLAS route, single tokens the int8 GEMV and
    /// the six-token turn its multi-pass loop over input rows.
    #[cfg(feature = "cuda")]
    #[test]
    fn an_int8_device_decoder_matches_a_quantized_host_or_skips_without_device() {
        match crate::cuda_training::cuda_doctor(0, 8192) {
            Ok(_) => {}
            Err(NetworkError::Cuda(message))
                if message.contains("NO_DEVICE") || message.contains("no CUDA-capable device") =>
            {
                crate::cuda_training::skip_without_cuda();
                return;
            }
            Err(error) => panic!("CUDA is present but the CUDA doctor failed: {error}"),
        }
        // BF16 decode of this model, int8 or not, lands within about 1.3e-2.
        // An expert width of 16 takes the routed int8 GEMV, 12 the per-expert
        // GEMMs its 16-byte loads need.
        for (moe_d_ff, mixed, tolerance) in [
            (12, false, 1e-3),
            (12, true, 3e-2),
            (16, false, 1e-3),
            (16, true, 3e-2),
        ] {
            let base = tiny()
                .moe_d_ff(moe_d_ff)
                .tie_embeddings(false)
                .mixed_precision(mixed)
                .build()
                .unwrap();
            let mut gpu = base.clone();
            gpu.set_int8_decode(true);
            gpu.to_cuda(0, 8192).unwrap();
            let mut cpu = base.clone();
            for block in &mut cpu.blocks {
                for linear in block.linears_mut() {
                    linear.weight.quantize();
                }
            }
            cpu.lm_head.as_mut().unwrap().weight.quantize();
            let mut host = cpu.decoder();
            let mut device = gpu.decoder();
            let prompt: Vec<u32> = (0..20).map(|i| (i * 5 % 13) as u32).collect();
            let turns: [&[u32]; 5] = [&prompt, &[7], &[2], &[3, 1, 4, 1, 5, 9], &[9]];
            for (turn, ids) in turns.iter().enumerate() {
                host.feed(ids).unwrap();
                device.feed(ids).unwrap();
                let host_logits = host.logits.as_ref().unwrap();
                let host_last = host_logits.row(host_logits.rows - 1);
                let device_logits = device.logits.as_ref().unwrap();
                for (index, (d, h)) in device_logits.data.iter().zip(host_last).enumerate() {
                    assert!(
                        (d - h).abs() <= tolerance,
                        "width {moe_d_ff}, mixed {mixed}, turn {turn}, logit {index}: {d} on the device vs {h}"
                    );
                }
            }
        }
    }

    /// Long enough for the device's fused single-row attention to split its
    /// history over several chunks and merge them, for one and two sequences.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_long_device_decode_matches_the_host_or_skips_without_device() {
        match crate::cuda_training::cuda_doctor(0, 8192) {
            Ok(_) => {}
            Err(NetworkError::Cuda(message))
                if message.contains("NO_DEVICE") || message.contains("no CUDA-capable device") =>
            {
                crate::cuda_training::skip_without_cuda();
                return;
            }
            Err(error) => panic!("CUDA is present but the CUDA doctor failed: {error}"),
        }
        let cpu = tiny()
            .max_seq_len(200)
            .mixed_precision(false)
            .build()
            .unwrap();
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        let prompt: Vec<u32> = (0..130).map(|i| (i * 7 % 13) as u32).collect();
        // The second sequence is padded by 90 positions, so whole chunks of
        // its history are padding.
        let prompts = [&prompt[..], &prompt[90..]];
        let mut hosts = prompts.map(|_| cpu.decoder());
        let mut device = gpu.batch_decoder(2).unwrap();
        for (host, prompt) in hosts.iter_mut().zip(prompts) {
            host.feed(prompt).unwrap();
        }
        device.feed(&prompts).unwrap();
        for step in 0..20u32 {
            let id = step % 13;
            device.feed(&[&[id], &[id]]).unwrap();
            let device_logits = device.logits.as_ref().unwrap();
            for (sequence, host) in hosts.iter_mut().enumerate() {
                host.feed(&[id]).unwrap();
                let host_logits = host.logits.as_ref().unwrap();
                let expected = host_logits.row(host_logits.rows - 1);
                for (d, h) in device_logits.row(sequence).iter().zip(expected) {
                    assert!(
                        (d - h).abs() <= 1e-3,
                        "step {step}: {d} on the device vs {h}"
                    );
                }
            }
        }
    }

    /// Feeds `batched` and one single-sequence host decoder per sequence the
    /// same turns, and checks every sequence's logits agree after each. The
    /// prompts differ in length, so a device pads them.
    fn assert_batch_matches_single(host: &TransformerLm, batched: &TransformerLm, tolerance: f32) {
        let turns: [[&[u32]; 3]; 4] = [
            [&[3, 8, 1, 5], &[9, 4], &[6, 6, 0, 13, 7, 2]],
            [&[7], &[2], &[10]],
            [&[2, 12], &[5, 1], &[8, 3]],
            [&[6], &[11], &[4]],
        ];
        let mut batch = batched.batch_decoder(3).unwrap();
        let mut singles: Vec<_> = (0..3).map(|_| host.decoder()).collect();
        for (turn, ids) in turns.iter().enumerate() {
            batch.feed(ids).unwrap();
            let batch_logits = batch.logits.as_ref().unwrap();
            for (sequence, single) in singles.iter_mut().enumerate() {
                single.feed(ids[sequence]).unwrap();
                let single_logits = single.logits.as_ref().unwrap();
                let expected = single_logits.row(single_logits.rows - 1);
                for (index, (b, h)) in batch_logits.row(sequence).iter().zip(expected).enumerate() {
                    assert!(
                        (b - h).abs() <= tolerance,
                        "turn {turn}, sequence {sequence}, logit {index}: {b} batched vs {h}"
                    );
                }
            }
        }
        assert!(batch.feed(&[&[1], &[2]]).is_err());
        assert!(batch.feed(&[&[1], &[], &[4]]).is_err());
        assert!(batch.feed(&[&[1], &[2, 3], &[4]]).is_err());
    }

    #[test]
    fn a_batch_decoder_matches_one_decoder_per_sequence() {
        let model = tiny().build().unwrap();
        assert_batch_matches_single(&model, &model, 1e-5);
        assert!(model.batch_decoder(0).is_err());
    }

    /// Checks per-token log-probabilities against the loss `evaluate` takes
    /// over the same sequence, and each one against a decoder's logits.
    fn assert_log_probabilities_match_the_loss(model: &TransformerLm, tolerance: f32) {
        let ids = [3, 8, 1, 5, 9, 4, 11];
        let scores = model.log_probabilities(&ids).unwrap();
        assert_eq!(scores.len(), ids.len() - 1);
        let loss = model
            .evaluate(&TokenBatch::new(&[ids]).unwrap())
            .unwrap()
            .lm_loss;
        let mean = -scores.iter().sum::<f32>() / scores.len() as f32;
        assert!(
            (mean - loss).abs() <= tolerance,
            "{mean} against loss {loss}"
        );
        let mut decoder = model.decoder();
        decoder.feed(&ids[..3]).unwrap();
        let logits = decoder.logits().unwrap();
        let log_sum = logits.iter().map(|l| l.exp()).sum::<f32>().ln();
        let expected = logits[ids[3] as usize] - log_sum;
        assert!(
            (scores[2] - expected).abs() <= tolerance,
            "{} against {expected}",
            scores[2]
        );
    }

    #[test]
    fn log_probabilities_match_the_loss_and_the_decoder() {
        assert_log_probabilities_match_the_loss(&tiny().build().unwrap(), 1e-5);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn device_log_probabilities_match_the_loss_or_skip_without_device() {
        match crate::cuda_training::cuda_doctor(0, 8192) {
            Ok(_) => {}
            Err(err) => {
                eprintln!("skipping: {err}");
                return;
            }
        }
        let mut model = tiny().build().unwrap();
        model.to_cuda(0, 8192).unwrap();
        assert_log_probabilities_match_the_loss(&model, 1e-3);
    }

    #[test]
    fn beam_search_finds_the_most_probable_continuation() {
        let model = tiny().build().unwrap();
        let prompt = [3, 8, 1];
        let greedy = model.generate(&prompt, 5, &mut Sampler::greedy()).unwrap();
        assert_eq!(model.generate_beam(&prompt, 5, 1, None).unwrap(), greedy);
        assert_eq!(
            model.generate_beam(&prompt, 5, 1, Some(greedy[1])).unwrap(),
            greedy[..2]
        );

        // With a beam per vocabulary id, two steps search every pair.
        let log_probabilities = |history: &[u32]| {
            let mut decoder = model.decoder();
            decoder.feed(history).unwrap();
            let logits = decoder.logits().unwrap().to_vec();
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let log_sum = max + logits.iter().map(|l| (l - max).exp()).sum::<f32>().ln();
            logits.into_iter().map(|l| l - log_sum).collect::<Vec<_>>()
        };
        let first = log_probabilities(&prompt);
        let mut best = (f32::NEG_INFINITY, vec![]);
        for a in 0..24u32 {
            let second = log_probabilities(&[3, 8, 1, a]);
            for b in 0..24u32 {
                let score = first[a as usize] + second[b as usize];
                if score > best.0 {
                    best = (score, vec![a, b]);
                }
            }
        }
        assert_eq!(model.generate_beam(&prompt, 2, 24, None).unwrap(), best.1);
        assert!(model.generate_beam(&prompt, 2, 0, None).is_err());
    }

    /// Forks a session mid-generation, continues the original and the fork
    /// differently, and checks each against a fresh session fed the same ids.
    fn assert_forks_continue_independently(model: &TransformerLm, tolerance: f32) {
        let mut sampler = Sampler::greedy();
        let mut original = model.decoder();
        original.feed(&[3, 8, 1, 5]).unwrap();
        original.next(&mut sampler).unwrap();
        let mut fork = original.fork().unwrap();
        original.feed(&[2, 9]).unwrap();
        fork.feed(&[7]).unwrap();
        for session in [&mut original, &mut fork] {
            session.next(&mut sampler).unwrap();
            let mut fresh = model.decoder();
            let history = session.history().to_vec();
            fresh.feed(&history).unwrap();
            for (a, b) in session
                .logits()
                .unwrap()
                .iter()
                .zip(fresh.logits().unwrap())
            {
                assert!((a - b).abs() <= tolerance, "{a} forked vs {b} fresh");
            }
        }
        assert_ne!(original.history(), fork.history());
    }

    #[test]
    fn a_forked_decoder_continues_independently() {
        assert_forks_continue_independently(&tiny().build().unwrap(), 1e-5);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn a_forked_device_decoder_continues_independently_or_skips_without_device() {
        match crate::cuda_training::cuda_doctor(0, 8192) {
            Ok(_) => {}
            Err(err) => {
                eprintln!("skipping: {err}");
                return;
            }
        }
        let mut model = tiny().build().unwrap();
        model.to_cuda(0, 8192).unwrap();
        assert_forks_continue_independently(&model, 1e-3);
    }

    #[test]
    fn pushing_the_argmax_of_the_logits_decodes_greedily() {
        let model = tiny().build().unwrap();
        let argmax = |logits: &[f32]| {
            (0..logits.len())
                .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
                .unwrap() as u32
        };
        let mut sampler = Sampler::greedy();
        let (mut sampled, mut pushed) = (model.decoder(), model.decoder());
        assert!(pushed.logits().is_err());
        sampled.feed(&[3, 8, 1]).unwrap();
        pushed.feed(&[3, 8, 1]).unwrap();
        let mut batch = model.batch_decoder(2).unwrap();
        batch.feed(&[&[3, 8, 1], &[5]]).unwrap();
        for _ in 0..6 {
            let id = argmax(pushed.logits().unwrap());
            assert_eq!(batch.logits(0).unwrap(), pushed.logits().unwrap());
            let other = argmax(batch.logits(1).unwrap());
            assert_eq!(sampled.next(&mut sampler).unwrap(), id);
            pushed.push(id).unwrap();
            batch.push(&[id, other]).unwrap();
        }
        assert_eq!(pushed.history(), sampled.history());
        assert_eq!(batch.history(0), sampled.history());
        assert!(batch.push(&[1]).is_err());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn a_device_batch_decoder_matches_host_decoders_or_skips_without_device() {
        match crate::cuda_training::cuda_doctor(0, 8192) {
            Ok(_) => {}
            Err(NetworkError::Cuda(message))
                if message.contains("NO_DEVICE") || message.contains("no CUDA-capable device") =>
            {
                crate::cuda_training::skip_without_cuda();
                return;
            }
            Err(error) => panic!("CUDA is present but the CUDA doctor failed: {error}"),
        }
        for (mixed, tolerance) in [(false, 1e-3), (true, 5e-2)] {
            let cpu = tiny().mixed_precision(mixed).build().unwrap();
            let mut gpu = cpu.clone();
            gpu.to_cuda(0, 8192).unwrap();
            assert_batch_matches_single(&cpu, &gpu, tolerance);
        }
    }

    /// A prompt wide enough for the fused flash kernel (heads of 64 under
    /// mixed precision, more than one 64-row tile, two sequences), even and
    /// with one sequence padded by more than a tile, then single steps and a
    /// 130-row turn that read the cache it filled. Measured error is under
    /// 4e-3; masking only each query tile's last key tile reaches 1.4e-2.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_device_prompt_at_head_width_64_matches_the_host_or_skips_without_device() {
        match crate::cuda_training::cuda_doctor(0, 8192) {
            Ok(_) => {}
            Err(NetworkError::Cuda(message))
                if message.contains("NO_DEVICE") || message.contains("no CUDA-capable device") =>
            {
                crate::cuda_training::skip_without_cuda();
                return;
            }
            Err(error) => panic!("CUDA is present but the CUDA doctor failed: {error}"),
        }
        let cpu = tiny()
            .d_model(128)
            .heads(4, 2, 64)
            .max_seq_len(300)
            .build()
            .unwrap();
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        let first: Vec<u32> = (0..130).map(|i| (i * 7 % 13) as u32).collect();
        let second: Vec<u32> = (0..130).map(|i| (i * 5 % 17) as u32).collect();
        for prompts in [[&first[..], &second[..]], [&first[..], &second[..40]]] {
            let mut hosts = prompts.map(|_| cpu.decoder());
            let mut device = gpu.batch_decoder(2).unwrap();
            device.feed(&prompts).unwrap();
            for (host, prompt) in hosts.iter_mut().zip(prompts) {
                host.feed(prompt).unwrap();
            }
            for step in 0..5u32 {
                // Step 2 is a second turn of several rows after the cache.
                let ids: Vec<u32> = match step {
                    2 => (0..130).map(|i| (i * 3 % 11) as u32).collect(),
                    _ => vec![step],
                };
                let device_logits = device.logits.as_ref().unwrap();
                for (sequence, host) in hosts.iter_mut().enumerate() {
                    let host_logits = host.logits.as_ref().unwrap();
                    let expected = host_logits.row(host_logits.rows - 1);
                    for (d, h) in device_logits.row(sequence).iter().zip(expected) {
                        assert!(
                            (d - h).abs() <= 1e-2,
                            "{}-token prompt, step {step}: {d} on the device vs {h}",
                            prompts[sequence].len()
                        );
                    }
                    host.feed(&ids).unwrap();
                }
                device.feed(&[&ids, &ids]).unwrap();
            }
        }
    }

    /// Speculative decoding against plain greedy decoding, with the target as
    /// its own draft (every proposal kept) and with an unrelated draft (most
    /// rejected), each run to `max_seq_len`.
    fn assert_speculative_matches_greedy(target: &TransformerLm, draft: &TransformerLm) {
        let prompt = [3, 1, 4];
        let expected = target
            .generate(&prompt, 29, &mut Sampler::greedy())
            .unwrap();
        for draft in [target, draft] {
            for lookahead in [1, 3, 8] {
                let got = target
                    .generate_speculative(draft, &prompt, 29, lookahead)
                    .unwrap();
                assert_eq!(got, expected, "lookahead {lookahead}");
            }
        }
        assert_eq!(
            target.generate_speculative(draft, &prompt, 5, 0).unwrap(),
            expected[..5]
        );
    }

    /// The next-token distribution `sampler` gives `model` after `history`.
    fn next_distribution(model: &TransformerLm, sampler: &Sampler, history: &[u32]) -> Vec<f32> {
        let mut decoder = model.decoder();
        decoder.feed(history).unwrap();
        let logits = decoder.logits.unwrap();
        sampler.probabilities(logits.row(logits.rows - 1), history)
    }

    #[test]
    fn sampled_speculative_decoding_draws_from_the_target() {
        let target = tiny().build().unwrap();
        let draft = tiny().n_layers(1).moe_layers([]).seed(99).build().unwrap();
        let mut sampler = Sampler::temperature(0.02, Some(5)).top_k(12);
        let prompt = [3u32, 1, 4];
        let vocab = 24;

        // The first two ids' marginals under plain sampling from the target.
        let first = next_distribution(&target, &sampler, &prompt);
        let mut second = vec![0.0; vocab];
        for (id, &weight) in first.iter().enumerate().filter(|(_, w)| **w > 0.0) {
            let after = next_distribution(&target, &sampler, &[3, 1, 4, id as u32]);
            for (total, p) in second.iter_mut().zip(after) {
                *total += weight * p;
            }
        }
        let distance = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum::<f32>() / 2.0
        };
        // A draft this far from the target is what makes the check bite:
        // keeping every proposal would sample the draft instead.
        let drafted = next_distribution(&draft, &sampler, &prompt);
        assert!(
            distance(&first, &drafted) > 0.3,
            "{}",
            distance(&first, &drafted)
        );

        let trials = 4000;
        let (mut seen_first, mut seen_second) = (vec![0.0; vocab], vec![0.0; vocab]);
        for _ in 0..trials {
            let got = target
                .generate_speculative_with(&draft, &prompt, 3, 2, &mut sampler)
                .unwrap();
            assert_eq!(got.len(), 3);
            seen_first[got[0] as usize] += 1.0 / trials as f32;
            seen_second[got[1] as usize] += 1.0 / trials as f32;
        }
        assert!(
            distance(&seen_first, &first) < 0.05,
            "{}",
            distance(&seen_first, &first)
        );
        assert!(
            distance(&seen_second, &second) < 0.05,
            "{}",
            distance(&seen_second, &second)
        );
    }

    #[test]
    fn speculative_decoding_matches_greedy_decoding() {
        let target = tiny().build().unwrap();
        let draft = tiny().n_layers(1).moe_layers([]).seed(99).build().unwrap();
        assert_speculative_matches_greedy(&target, &draft);
        let other_vocab = tiny().vocab_size(25).build().unwrap();
        assert!(
            target
                .generate_speculative(&other_vocab, &[1], 4, 2)
                .is_err()
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn device_speculative_decoding_matches_greedy_or_skips_without_device() {
        match crate::cuda_training::cuda_doctor(0, 8192) {
            Ok(_) => {}
            Err(NetworkError::Cuda(message))
                if message.contains("NO_DEVICE") || message.contains("no CUDA-capable device") =>
            {
                crate::cuda_training::skip_without_cuda();
                return;
            }
            Err(error) => panic!("CUDA is present but the CUDA doctor failed: {error}"),
        }
        let mut target = tiny().build().unwrap();
        let mut draft = tiny().n_layers(1).moe_layers([]).seed(99).build().unwrap();
        target.to_cuda(0, 8192).unwrap();
        draft.to_cuda(0, 8192).unwrap();
        assert_speculative_matches_greedy(&target, &draft);
    }

    #[test]
    fn expert_loads_report_each_moe_layer_and_sum_to_one() {
        let batch = TokenBatch::new(&[vec![3u32, 8, 1, 5, 2], vec![9, 4, 0]]).unwrap();
        let (_, cache) = tiny().build().unwrap().forward_batch(&batch).unwrap();
        let loads = cache.expert_loads();
        assert_eq!(loads.len(), 2);
        for layer in &loads {
            assert_eq!(layer.len(), 4);
            assert!((layer.iter().sum::<f32>() - 1.0).abs() < 1e-6);
            // Eight real tokens, two slots each: every share is a multiple of 1/16.
            assert!(layer.iter().all(|share| (share * 16.0).fract() == 0.0));
        }

        let dense = tiny().moe_layers([]).build().unwrap();
        assert!(
            dense
                .forward_batch(&batch)
                .unwrap()
                .1
                .expert_loads()
                .is_empty()
        );
    }

    #[test]
    fn masked_training_needs_a_bidirectional_model_and_drives_the_loss_down() {
        use crate::masked_lm::MaskedBatch;

        // Every sequence is the same, so the model can learn to reconstruct a
        // hole in it from the tokens on both sides.
        let sequences = [[3u32, 4, 5, 6, 7, 8], [3, 4, 5, 6, 7, 8]];
        let batch = MaskedBatch::corrupt(&sequences, 24, 1, 0.3, Some(5)).unwrap();

        let mut causal = tiny().optimizer(Optimizer::adam(3e-3)).build().unwrap();
        let error = causal.train_step_masked(&batch).unwrap_err().to_string();
        assert!(error.contains("bidirectional"), "{error}");

        let mut model = tiny()
            .bidirectional(true)
            .optimizer(Optimizer::adam(3e-3))
            .build()
            .unwrap();
        let first = model.train_step_masked(&batch).unwrap().lm_loss;
        for _ in 0..40 {
            model.train_step_masked(&batch).unwrap();
        }
        let last = model.evaluate_masked(&batch).unwrap().lm_loss;

        assert!(last < first * 0.5, "{first} -> {last}");
    }

    #[test]
    fn a_bidirectional_model_carries_the_flag_to_every_block_and_back_from_disk() {
        let mut model = tiny().bidirectional(true).build().unwrap();
        assert!(
            model
                .blocks
                .iter()
                .all(|block| !block.attention().is_causal())
        );

        let path = std::env::temp_dir().join("rb_bidirectional.rbw");
        model.save_bin(&path, Precision::F32).unwrap();
        let loaded = TransformerLm::load_bin(&path).unwrap();
        std::fs::remove_file(&path).ok();

        assert!(!loaded.config.causal);
        assert!(
            loaded
                .blocks
                .iter()
                .all(|block| !block.attention().is_causal())
        );
        // Generation needs a cache, and a cache needs causality.
        assert!(
            loaded
                .generate(&[1, 2, 3], 4, &mut crate::sampling::Sampler::greedy())
                .is_err()
        );
    }

    #[test]
    fn forward_produces_one_logit_row_per_token() {
        let model = tiny().build().unwrap();
        let (logits, _) = model.forward_train(&[[1, 2, 3, 4]]).unwrap();

        assert_eq!((logits.rows, logits.cols), (4, 24));
    }

    #[test]
    fn the_configured_layers_are_the_moe_layers() {
        let model = tiny().build().unwrap();

        assert!(!model.blocks[0].feed_forward.is_moe());
        assert!(model.blocks[1].feed_forward.is_moe());
        assert!(model.blocks[2].feed_forward.is_moe());
    }

    #[test]
    fn module_and_config_parameter_counts_agree() {
        for tied in [true, false] {
            let builder = tiny().tie_embeddings(tied);
            let predicted = builder.parameter_counts();
            let model = builder.build().unwrap();

            assert_eq!(model.parameter_counts(), predicted, "tied: {tied}");
        }
    }

    #[test]
    fn a_sparse_model_has_more_total_than_active_parameters() {
        let counts = tiny().experts(16, 2).parameter_counts();

        assert!(counts.total > counts.active);
        assert!(counts.sparsity_ratio() > 1.0);
    }

    #[test]
    fn a_fully_dense_model_has_no_inactive_parameters() {
        let counts = tiny().moe_layers([]).parameter_counts();

        assert_eq!(counts.total, counts.active);
        assert!((counts.sparsity_ratio() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn the_default_configuration_lands_in_the_fifty_million_range() {
        let counts = TransformerConfig::default().parameter_counts();

        assert!((40e6..80e6).contains(&(counts.total as f64)), "{counts}");
        assert!((20e6..60e6).contains(&(counts.active as f64)), "{counts}");
    }

    #[test]
    fn tying_embeddings_removes_the_output_projection() {
        let tied = tiny().tie_embeddings(true).build().unwrap();
        let untied = tiny().tie_embeddings(false).build().unwrap();

        assert!(tied.lm_head.is_none());
        assert!(untied.lm_head.is_some());
        assert_eq!(
            untied.parameter_counts().total - tied.parameter_counts().total,
            24 * 16
        );
    }

    #[test]
    fn a_cached_decode_reproduces_the_full_sequence_forward() {
        let model = tiny().build().unwrap();
        let ids = [5u32, 9, 2, 17, 3];
        let (expected, _) = model.forward_train(&[&ids[..]]).unwrap();

        let mut caches = model.new_mixer_states();
        for (position, &id) in ids.iter().enumerate() {
            let logits = model.forward_cached(&[id], &mut caches).unwrap();
            for (actual, expected) in logits.data.iter().zip(expected.row(position)) {
                assert!(
                    (actual - expected).abs() < 1e-3,
                    "position {position}: {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn a_prefill_then_decode_reproduces_the_full_sequence_forward() {
        let model = tiny().build().unwrap();
        let ids = [7u32, 1, 12, 4];
        let (expected, _) = model.forward_train(&[&ids[..]]).unwrap();

        let mut caches = model.new_mixer_states();
        model.forward_cached(&ids[..2], &mut caches).unwrap();
        let logits = model.forward_cached(&ids[2..3], &mut caches).unwrap();

        for (actual, expected) in logits.data.iter().zip(expected.row(2)) {
            assert!((actual - expected).abs() < 1e-3);
        }
    }

    #[test]
    fn evaluate_reports_the_loss_a_step_would_and_changes_nothing() {
        let mut model = tiny().build().unwrap();
        let batch = TokenBatch::new(&[[1u32, 2, 3, 4], [5, 6, 7, 8]]).unwrap();

        let before = model.evaluate(&batch).unwrap();
        // Same value twice: evaluating must not have moved the weights.
        assert_eq!(before, model.evaluate(&batch).unwrap());

        // `train_step_batch` reports the loss it measured before updating, so
        // the two have to agree.
        let stepped = model.train_step_batch(&batch).unwrap();
        assert!((before.lm_loss - stepped.lm_loss).abs() < 1e-6);
        assert!(model.evaluate(&batch).unwrap().lm_loss < before.lm_loss);
        assert!((before.perplexity() - before.lm_loss.exp()).abs() < 1e-4);
    }

    #[test]
    fn greedy_generation_matches_a_hand_written_decode_loop() {
        let model = tiny().build().unwrap();
        let prompt = [7u32, 1, 12];

        let generated = model
            .generate(&prompt, 5, &mut crate::Sampler::greedy())
            .unwrap();

        let mut caches = model.new_mixer_states();
        let mut logits = model.forward_cached(&prompt, &mut caches).unwrap();
        let mut expected = Vec::new();
        for _ in 0..5 {
            let row = logits.row(logits.rows - 1);
            let next = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            expected.push(next);
            logits = model.forward_cached(&[next], &mut caches).unwrap();
        }
        assert_eq!(generated, expected);
    }

    #[test]
    fn a_callback_sees_every_token_and_can_stop_the_generation() {
        let model = tiny().build().unwrap();
        let prompt = [7u32, 1, 12];

        let mut seen = Vec::new();
        let all = model
            .generate_with(&prompt, 5, &mut crate::Sampler::greedy(), |id| {
                seen.push(id);
                true
            })
            .unwrap();
        assert_eq!(seen, all);
        assert_eq!(all.len(), 5);

        // Stopping on the second token keeps it: it was sampled.
        let mut count = 0;
        let stopped = model
            .generate_with(&prompt, 5, &mut crate::Sampler::greedy(), |_| {
                count += 1;
                count < 2
            })
            .unwrap();
        assert_eq!(stopped, all[..2]);
    }

    #[test]
    fn a_decoder_continues_across_turns_and_matches_generate() {
        let model = tiny().build().unwrap();
        let prompt = [7u32, 1, 12];

        let expected = model
            .generate(&prompt, 5, &mut crate::Sampler::greedy())
            .unwrap();

        let mut decoder = model.decoder();
        // Sampling before a prompt has nothing to sample from.
        assert!(decoder.next(&mut crate::Sampler::greedy()).is_err());

        decoder.feed(&prompt).unwrap();
        let mut sampler = crate::Sampler::greedy();
        let generated: Vec<u32> = (0..5)
            .map(|_| decoder.next(&mut sampler).unwrap())
            .collect();
        assert_eq!(generated, expected);
        assert_eq!(decoder.history().len(), prompt.len() + 5);

        // A second turn continues from the same caches, and the result is what
        // a fresh generation over the whole history would have produced.
        let turn = [3u32, 4];
        decoder.feed(&turn).unwrap();
        let after = decoder.next(&mut sampler).unwrap();

        let mut whole = prompt.to_vec();
        whole.extend(&generated);
        whole.extend(&turn);
        assert_eq!(
            after,
            model
                .generate(&whole, 1, &mut crate::Sampler::greedy())
                .unwrap()[0]
        );

        // Deferring the forward pass means a session can fill the context
        // exactly, as `generate` can.
        let mut decoder = model.decoder();
        decoder.feed(&[3]).unwrap();
        // 32 tokens from a one-token prompt, the same count `generate` manages,
        // because the last one is never run back through the model.
        for _ in 0..32 {
            decoder.next(&mut sampler).unwrap();
        }
        assert_eq!(decoder.history().len(), 33);
        assert!(decoder.next(&mut sampler).is_err());
    }

    #[test]
    fn generation_can_fill_the_context_exactly() {
        let model = tiny().build().unwrap();
        // The final token needs no forward pass, so a run that ends on
        // `max_seq_len` must not overflow the cache.
        let generated = model
            .generate(&[3], 32, &mut crate::Sampler::greedy())
            .unwrap();
        assert_eq!(generated.len(), 32);
        assert!(
            model
                .generate(&[3], 33, &mut crate::Sampler::greedy())
                .is_err()
        );
    }

    #[test]
    fn generation_rejects_an_empty_prompt() {
        let model = tiny().build().unwrap();
        assert!(
            model
                .generate(&[], 4, &mut crate::Sampler::greedy())
                .is_err()
        );
    }

    #[test]
    fn end_to_end_backward_matches_finite_differences_on_the_embedding() {
        let mut model = tiny()
            .moe_layers([1])
            .aux_loss_weight(0.0)
            .router_z_loss_weight(0.0)
            .build()
            .unwrap();
        let ids = [3u32, 8, 1, 5];

        let (logits, cache) = model.forward_train(&[&ids[..]]).unwrap();
        let loss = causal_lm_loss(&logits, &ids).unwrap();
        model.zero_grad();
        model.backward(&cache, &loss.grad_logits).unwrap();
        let analytic = model.embedding.weight.grad.data.clone();

        // Only the rows the sequence actually used can have a gradient, so the
        // probe walks one of those. The step stays small because top-k routing
        // is a step function: a larger nudge flips a token to another expert and
        // the numeric slope then measures a jump, not a derivative.
        let epsilon = 1e-4;
        let row = 8usize;
        for column in 0..model.config.d_model {
            let index = row * model.config.d_model + column;
            let mut probe = model.clone();
            probe.embedding.weight.value.data[index] += epsilon;
            let high = causal_lm_loss(&probe.forward_train(&[&ids[..]]).unwrap().0, &ids)
                .unwrap()
                .loss;
            probe.embedding.weight.value.data[index] -= 2.0 * epsilon;
            let low = causal_lm_loss(&probe.forward_train(&[&ids[..]]).unwrap().0, &ids)
                .unwrap()
                .loss;
            let numeric = (high - low) / (2.0 * epsilon);
            assert!(
                (analytic[index] - numeric).abs() < 1e-2,
                "column {column}: {} vs {numeric}",
                analytic[index]
            );
        }
    }

    #[test]
    fn a_zero_residual_scale_makes_a_layer_the_identity() {
        let mut model = tiny().build().unwrap();
        let ids = [3u32, 8, 1, 5];
        let mut shorter = model.clone();
        shorter.blocks.pop();
        shorter.config.n_layers = 2;
        let (expected, _) = shorter.forward_train(&[&ids[..]]).unwrap();

        model.set_residual_scales(&[1.0, 1.0, 0.0]).unwrap();
        let (actual, _) = model.forward_train(&[&ids[..]]).unwrap();
        assert_eq!(actual.data, expected.data);

        let mut caches = model.new_mixer_states();
        let decoded = model.forward_cached(&ids, &mut caches).unwrap();
        for (got, want) in decoded.data.iter().zip(&expected.data) {
            assert!((got - want).abs() < 1e-4, "{got} vs {want}");
        }

        // One factor per layer, or none at all.
        assert!(model.set_residual_scales(&[1.0]).is_err());
        assert!(model.set_residual_scales(&[1.0, f32::NAN, 1.0]).is_err());
        model.set_residual_scales(&[]).unwrap();
        let (full, _) = model.forward_train(&[&ids[..]]).unwrap();
        assert_ne!(full.data, expected.data);
    }

    #[test]
    fn residual_scale_gradient_matches_finite_differences() {
        let mut model = tiny()
            .moe_layers([1])
            .aux_loss_weight(0.0)
            .router_z_loss_weight(0.0)
            .build()
            .unwrap();
        model.set_residual_scales(&[1.0, 0.6, 0.3]).unwrap();
        let ids = [3u32, 8, 1, 5];
        let loss_of = |probe: &TransformerLm| {
            causal_lm_loss(&probe.forward_train(&[&ids[..]]).unwrap().0, &ids)
                .unwrap()
                .loss
        };

        let (logits, cache) = model.forward_train(&[&ids[..]]).unwrap();
        let loss = causal_lm_loss(&logits, &ids).unwrap();
        model.zero_grad();
        model.backward(&cache, &loss.grad_logits).unwrap();

        // The embedding sees every block's input gradient; the two weights sit
        // inside scaled branches, one per branch kind.
        let epsilon = 1e-4;
        let d_model = model.config.d_model;
        type Probe = fn(&mut TransformerLm) -> &mut Param;
        let probes: [(&str, Probe, usize); 3] = [
            ("embedding", |m| &mut m.embedding.weight, 8 * d_model),
            (
                "attention output",
                |m| &mut m.blocks[2].attention_mut().output.weight,
                0,
            ),
            (
                "feed-forward down",
                |m| match &mut m.blocks[2].feed_forward {
                    FeedForward::SwiGlu(ffn) => &mut ffn.down.weight,
                    _ => unreachable!("block 2 is dense here"),
                },
                0,
            ),
        ];
        for (label, param, first) in probes {
            let analytic = param(&mut model).grad.data.clone();
            for (index, &analytic) in analytic.iter().enumerate().skip(first).take(8) {
                let mut probe = model.clone();
                param(&mut probe).value.data[index] += epsilon;
                let high = loss_of(&probe);
                param(&mut probe).value.data[index] -= 2.0 * epsilon;
                let low = loss_of(&probe);
                let numeric = (high - low) / (2.0 * epsilon);
                assert!(
                    (analytic - numeric).abs() < 1e-2,
                    "{label} {index}: {analytic} vs {numeric}"
                );
            }
            assert!(analytic[first..first + 8].iter().any(|&g| g.abs() > 1e-3));
        }
    }

    fn looped(count: usize) -> TransformerLm {
        tiny()
            .n_layers(4)
            .moe_layers([])
            .looping(LoopConfig {
                start: 1,
                len: 2,
                count,
            })
            .build()
            .unwrap()
    }

    #[test]
    fn a_looped_model_runs_its_schedule_and_one_pass_is_the_plain_model() {
        assert_eq!(looped(3).config.schedule(), [0, 1, 2, 1, 2, 1, 2, 3]);
        let ids = [3u32, 8, 1, 5, 2];
        let plain = tiny().n_layers(4).moe_layers([]).build().unwrap();
        // Looping adds no weights, so the same seed builds the same blocks.
        assert_eq!(looped(3).parameter_counts(), plain.parameter_counts());
        let (expected, _) = plain.forward_train(&[&ids[..]]).unwrap();
        assert_eq!(
            looped(1).forward_train(&[&ids[..]]).unwrap().0.data,
            expected.data
        );

        let mut model = looped(3);
        let (thrice, _) = model.forward_train(&[&ids[..]]).unwrap();
        assert_ne!(thrice.data, expected.data);
        // Cached decoding, one token at a time, follows the same schedule.
        let mut caches = model.new_mixer_states();
        assert_eq!(caches.len(), 8);
        for (position, &id) in ids.iter().enumerate() {
            let row = model.forward_cached(&[id], &mut caches).unwrap();
            for (got, want) in row.data.iter().zip(thrice.row(position)) {
                assert!((got - want).abs() < 1e-4, "{got} vs {want}");
            }
        }

        model.set_loop_count(1).unwrap();
        assert_eq!(
            model.forward_train(&[&ids[..]]).unwrap().0.data,
            expected.data
        );
        assert!(model.set_loop_count(0).is_err());
        assert!(tiny().build().unwrap().set_loop_count(2).is_err());
        assert!(
            tiny()
                .looping(LoopConfig {
                    start: 2,
                    len: 2,
                    count: 2
                })
                .build()
                .is_err()
        );

        let path = std::env::temp_dir().join("rb_looped_round_trip.rbw");
        looped(3).save_bin(&path, Precision::F32).unwrap();
        let loaded = TransformerLm::load_bin(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(
            loaded.forward_train(&[&ids[..]]).unwrap().0.data,
            thrice.data
        );
    }

    #[test]
    fn a_moe_layer_in_the_loop_has_a_router_per_pass() {
        let looped_moe = |count| {
            tiny().n_layers(4).moe_layers([1, 3]).looping(LoopConfig {
                start: 1,
                len: 2,
                count,
            })
        };
        let mut model = looped_moe(3).build().unwrap();
        assert_eq!(model.config.moe_passes, 3);
        assert_eq!(model.config.schedule_passes(), [0, 0, 0, 1, 1, 2, 2, 0]);
        // Layer 1 loops and has three routers, layer 3 does not and has one.
        let routers = |model: &TransformerLm, layer: usize| match &model.blocks[layer].feed_forward
        {
            FeedForward::Moe(moe) => moe.router.passes(),
            _ => unreachable!(),
        };
        assert_eq!(routers(&model, 1), 3);
        assert_eq!(routers(&model, 3), 1);
        let plain = looped_moe(1).build().unwrap().parameter_counts();
        let counts = model.parameter_counts();
        let router = 4 * 16;
        assert_eq!(counts.total, plain.total + 2 * router);
        assert_eq!(counts.active, plain.active);

        // A batch through the loop reads one load per pass of layer 1.
        let batch = TokenBatch::new(&[vec![3u32, 8, 1, 5, 2]]).unwrap();
        let (_, cache) = model.forward_batch(&batch).unwrap();
        assert_eq!(cache.expert_loads().len(), 4);

        // Fewer passes leave routers idle; more passes than routers is refused.
        model.set_loop_count(2).unwrap();
        model.forward_batch(&batch).unwrap();
        assert!(model.set_loop_count(4).is_err());
        let mut config = model.config.clone();
        config.looping.as_mut().unwrap().count = 4;
        assert!(config.validate().is_err());

        // A 6.0 config has no moe_passes and reads one.
        let mut json = serde_json::to_value(&tiny().build().unwrap().config).unwrap();
        json.as_object_mut().unwrap().remove("moe_passes");
        let old: TransformerConfig = serde_json::from_value(json).unwrap();
        assert_eq!(old.moe_passes, 1);
    }

    #[test]
    fn features_add_their_weights_round_trip_and_stay_off_the_host() {
        let features = LmFeatures {
            qk_norm: true,
            attention_gate: Some(AttentionGate::Head),
            value_residual: true,
            logit_softcap: Some(30.0),
            ngram: Some(NgramConfig {
                orders: vec![2, 3],
                buckets: 11,
            }),
        };
        let build = || {
            tiny()
                .moe_layers([])
                .features(features.clone())
                .build()
                .unwrap()
        };
        let plain = tiny().moe_layers([]).build().unwrap();
        let mut model = build();
        let c = &model.config;
        // Gains 2 * head_dim, gate n_heads * d_model per layer, a value mix
        // from the second layer on, and the tables.
        let added = c.n_layers * (2 * c.head_dim + c.n_heads * c.d_model)
            + (c.n_layers - 1)
            + 2 * 11 * c.d_model;
        let counts = model.parameter_counts();
        assert_eq!(counts, c.parameter_counts());
        assert_eq!(counts.total, plain.parameter_counts().total + added);
        assert_eq!(
            counts.active,
            plain.parameter_counts().active + added - 2 * 10 * c.d_model
        );
        // The same seed builds the same base weights.
        assert_eq!(model.embedding, plain.embedding);
        assert_eq!(model.blocks, plain.blocks);

        let ids = [3u32, 8, 1, 5, 2];
        assert!(model.forward_train(&[&ids[..]]).is_err());

        model.extras[0].value.data[0] = 0.25;
        let path = std::env::temp_dir().join("rb_features_round_trip.rbw");
        model.save_bin(&path, Precision::F32).unwrap();
        let loaded = TransformerLm::load_bin(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(loaded.config.features, features);
        assert_eq!(loaded.extras, model.extras);

        assert!(
            tiny()
                .features(LmFeatures {
                    ngram: Some(NgramConfig {
                        orders: vec![1],
                        buckets: 11
                    }),
                    ..LmFeatures::default()
                })
                .build()
                .is_err()
        );
        // Windows that end on the same tokens share a row.
        let a = ngram_bucket(&[4, 9, 2], 2, 2, 1000);
        assert_eq!(a, ngram_bucket(&[7, 9, 2], 2, 2, 1000));
        assert_ne!(a, ngram_bucket(&[4, 9, 2], 2, 3, 1000));
    }

    #[test]
    fn looped_gradients_match_finite_differences() {
        let mut model = looped(3);
        let ids = [3u32, 8, 1, 5];
        let loss_of = |probe: &TransformerLm| {
            causal_lm_loss(&probe.forward_train(&[&ids[..]]).unwrap().0, &ids)
                .unwrap()
                .loss
        };
        let (logits, cache) = model.forward_train(&[&ids[..]]).unwrap();
        let loss = causal_lm_loss(&logits, &ids).unwrap();
        model.zero_grad();
        model.backward(&cache, &loss.grad_logits).unwrap();

        // A weight inside the loop collects all three passes; the prelude's
        // sees them through the loop's input gradient.
        let epsilon = 1e-3;
        type Probe = fn(&mut TransformerLm) -> &mut Param;
        let probes: [(&str, Probe); 3] = [
            ("looped attention output", |m| {
                &mut m.blocks[1].attention_mut().output.weight
            }),
            ("looped norm", |m| &mut m.blocks[2].feed_forward_norm.weight),
            ("prelude attention output", |m| {
                &mut m.blocks[0].attention_mut().output.weight
            }),
        ];
        for (label, param) in probes {
            let analytic = param(&mut model).grad.data.clone();
            for (index, &analytic) in analytic.iter().enumerate().take(8) {
                let mut probe = model.clone();
                param(&mut probe).value.data[index] += epsilon;
                let high = loss_of(&probe);
                param(&mut probe).value.data[index] -= 2.0 * epsilon;
                let low = loss_of(&probe);
                let numeric = (high - low) / (2.0 * epsilon);
                assert!(
                    (analytic - numeric).abs() < 1e-2,
                    "{label} {index}: {analytic} vs {numeric}"
                );
            }
            assert!(
                analytic[..8].iter().any(|&g| g.abs() > 1e-3),
                "{label} has no gradient"
            );
        }
    }

    /// Two training steps and a decode on the device against the host: the
    /// looped blocks' gradients add up across passes on both, and each pass
    /// keeps its own key/value cache.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_looped_model_on_the_device_matches_the_host_or_skips_without_device() {
        if crate::cuda_training::cuda_doctor(0, 8192).is_err() {
            return;
        }
        let mut host = looped(3);
        host.set_mixed_precision(false);
        let mut device = host.clone();
        device.to_cuda(0, 8192).unwrap();
        let batch = [[3u32, 8, 1, 5, 2, 9, 4, 7], [9, 4, 4, 0, 11, 6, 2, 1]];
        for _ in 0..2 {
            host.train_step(&batch).unwrap();
            device.train_step(&batch).unwrap();
        }
        let (mut host_decoder, mut device_decoder) = (host.decoder(), device.decoder());
        for ids in [&[3u32, 8, 1, 5][..], &[7], &[9, 4]] {
            host_decoder.feed(ids).unwrap();
            device_decoder.feed(ids).unwrap();
            let host_logits = host_decoder.logits.as_ref().unwrap();
            let host_last = host_logits.row(host_logits.rows - 1);
            for (d, h) in device_decoder
                .logits
                .as_ref()
                .unwrap()
                .data
                .iter()
                .zip(host_last)
            {
                assert!((d - h).abs() < 1e-3, "{d} on the device vs {h}");
            }
        }
        drop((host_decoder, device_decoder));
        device.sync_from_device().unwrap();
        for (index, (h, d)) in host
            .params_mut()
            .into_iter()
            .zip(device.params_mut())
            .enumerate()
        {
            for (&h, &d) in h.value.data.iter().zip(&d.value.data) {
                assert!(
                    (h - d).abs() < 1e-3,
                    "parameter {index}: host {h}, device {d}"
                );
            }
        }
    }

    /// Pins the 5.1 model: a refactor of the block (the 6.0 mixers) must build
    /// the same weights from the same seed, read 5.1 files, and compute the
    /// same logits and loss. The fixture and constants came from 5.1.0.
    #[test]
    fn a_config_without_mixers_builds_the_5_0_model() {
        const LOGITS: [f32; 24] = [
            0.014020483,
            0.0273013,
            -0.056542404,
            0.03289652,
            0.066815525,
            -0.032944154,
            -0.058715127,
            -0.035356313,
            -0.055157978,
            0.025623696,
            -0.09250715,
            -0.012717845,
            0.0026453622,
            -0.062076245,
            -0.040570796,
            -0.016433582,
            0.04333025,
            -0.020103905,
            0.0032092477,
            -0.056234356,
            0.0153030325,
            0.01688585,
            -0.046302848,
            0.049567167,
        ];
        let fixture = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_5_1.rbw");
        for mut model in [
            tiny().build().unwrap(),
            TransformerLm::load_bin(fixture).unwrap(),
        ] {
            let (logits, _) = model.forward_train(&[&[3u32, 8, 1, 5, 2][..]]).unwrap();
            for (got, want) in logits.data.iter().zip(LOGITS) {
                assert!((got - want).abs() < 1e-6, "{got} vs {want}");
            }
            let loss = model.train_step(&[&[3u32, 8, 1, 5, 2, 7, 4][..]]).unwrap();
            assert!((loss.lm_loss - 3.1735203).abs() < 1e-5, "{}", loss.lm_loss);
            assert!(
                (loss.auxiliary_loss - 0.02625504).abs() < 1e-6,
                "{}",
                loss.auxiliary_loss
            );
        }
    }

    #[test]
    fn mixers_must_name_every_layer_and_only_built_kinds() {
        assert!(tiny().mixers([MixerKind::Attention; 3]).build().is_ok());
        assert!(tiny().mixers([MixerKind::Attention; 2]).build().is_err());
        let error = tiny()
            .mixers([MixerKind::Attention, MixerKind::Mla, MixerKind::Attention])
            .build()
            .unwrap_err();
        assert!(
            error.to_string().contains("TransformerConfig::mla"),
            "{error}"
        );
        assert!(tiny_mla().bidirectional(true).build().is_err());
        let hybrid = [
            MixerKind::Attention,
            MixerKind::GatedDelta,
            MixerKind::Attention,
        ];
        let error = tiny().mixers(hybrid).build().unwrap_err();
        assert!(error.to_string().contains("gated_delta config"), "{error}");
        assert!(
            tiny()
                .mixers(hybrid)
                .gated_delta(small_gated_delta())
                .build()
                .is_ok()
        );
    }

    fn small_gated_delta() -> GatedDeltaConfig {
        GatedDeltaConfig {
            n_heads: 2,
            key_dim: 4,
            value_dim: 6,
            gate_rank: 3,
            chunk: 4,
            ..GatedDeltaConfig::default()
        }
    }

    /// Attention in layer 0, MLA in layers 1 and 2 (one dense, one routed).
    fn tiny_mla() -> TransformerBuilder {
        tiny()
            .mixers([MixerKind::Attention, MixerKind::Mla, MixerKind::Mla])
            .mla(MlaConfig::new(2, 4, 4, 8, 6))
    }

    #[test]
    fn an_mla_model_trains_on_the_host() {
        let mut model = tiny_mla().optimizer(Optimizer::adam(3e-3)).build().unwrap();
        assert!(matches!(model.blocks[1].mixer, Mixer::Mla(_)));
        let sequence = [[1u32, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6]];
        let first = model.train_step(&sequence).unwrap().lm_loss;
        let mut last = first;
        for _ in 0..30 {
            last = model.train_step(&sequence).unwrap().lm_loss;
        }
        assert!(last < first * 0.7, "{first} -> {last}");
    }

    #[test]
    fn checkpointed_mla_blocks_give_the_same_step() {
        let sequence = [[1u32, 2, 3, 4, 5, 6, 7, 8]];
        let mut plain = tiny_mla().build().unwrap();
        let mut checkpointed = tiny_mla().checkpoint([0, 1, 2]).build().unwrap();
        for _ in 0..2 {
            let a = plain.train_step(&sequence).unwrap().lm_loss;
            let b = checkpointed.train_step(&sequence).unwrap().lm_loss;
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn an_mla_model_round_trips_through_save_bin() {
        let mut model = tiny_mla().build().unwrap();
        let path = std::env::temp_dir().join("rb_mla_round_trip.rbw");
        model.save_bin(&path, Precision::F32).unwrap();
        let loaded = TransformerLm::load_bin(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(loaded.config, model.config);
        assert_eq!(loaded.blocks, model.blocks);

        let json = serde_json::to_string(&model).unwrap();
        let restored: TransformerLm = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.blocks, model.blocks);
    }

    #[test]
    fn a_header_whose_gated_delta_layer_is_huge_is_refused() {
        let mut model = tiny()
            .mixers([
                MixerKind::Attention,
                MixerKind::GatedDelta,
                MixerKind::Attention,
            ])
            .gated_delta(small_gated_delta())
            .build()
            .unwrap();
        let path = std::env::temp_dir().join("rb_gated_delta_huge.rbw");
        model.save_bin(&path, Precision::F32).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let length = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        let mut header: serde_json::Value =
            serde_json::from_slice(&bytes[16..16 + length]).unwrap();
        // Nothing else in the header grows, so only the Gated DeltaNet
        // weights can make the file too short.
        header["config"]["gated_delta"]["key_dim"] = serde_json::json!(1u64 << 40);
        let header = serde_json::to_vec(&header).unwrap();
        let mut crafted = bytes[..8].to_vec();
        crafted.extend((header.len() as u64).to_le_bytes());
        crafted.extend(&header);
        crafted.extend(&bytes[16 + length..]);
        std::fs::write(&path, crafted).unwrap();
        let result = TransformerLm::load_bin(&path);
        std::fs::remove_file(&path).ok();
        let error = result.expect_err("a crafted header must be refused");
        assert!(error.to_string().contains("does not fit"), "{error}");
    }

    #[test]
    fn a_header_whose_mla_rope_tables_are_huge_is_refused() {
        let mut model = tiny_mla().build().unwrap();
        let path = std::env::temp_dir().join("rb_mla_huge_rope.rbw");
        model.save_bin(&path, Precision::F32).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let length = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        let mut header: serde_json::Value =
            serde_json::from_slice(&bytes[16..16 + length]).unwrap();
        // The attention table alone (4 x 2^26) sits right at the old bound;
        // the two MLA layers each build another 4 x 2^26 table on top.
        header["config"]["max_seq_len"] = serde_json::json!(1u64 << 26);
        let header = serde_json::to_vec(&header).unwrap();
        let mut crafted = bytes[..8].to_vec();
        crafted.extend((header.len() as u64).to_le_bytes());
        crafted.extend(&header);
        crafted.extend(&bytes[16 + length..]);
        std::fs::write(&path, crafted).unwrap();
        let result = TransformerLm::load_bin(&path);
        std::fs::remove_file(&path).ok();
        let error = result.expect_err("a crafted header must be refused");
        assert!(error.to_string().contains("does not fit"), "{error}");
    }

    #[test]
    fn parameter_counts_include_mla() {
        let model = tiny_mla().build().unwrap();
        assert_eq!(model.parameter_counts(), model.config.parameter_counts());

        let kaze = |mixers: Vec<MixerKind>| {
            let mut config = TransformerConfig {
                d_model: 1024,
                n_layers: 1,
                n_heads: 16,
                n_kv_heads: 4,
                head_dim: 64,
                moe_layers: Vec::new(),
                mixers,
                ..TransformerConfig::default()
            };
            config.mla = Some(MlaConfig::kaze());
            config.parameter_counts().total
        };
        let attention = 2 * 1024 * 16 * 64 + 2 * 1024 * 4 * 64;
        assert_eq!(
            kaze(vec![MixerKind::Mla]) - kaze(vec![MixerKind::Attention]) + attention,
            2_818_304
        );
    }

    #[test]
    fn an_mla_model_decodes_on_the_host() {
        let model = tiny_mla().build().unwrap();
        assert_log_probabilities_match_the_loss(&model, 1e-4);
        assert_forks_continue_independently(&model, 1e-4);
        assert_batch_matches_single(&model, &model, 1e-4);
        // Speculative decoding takes rejected tokens back out of the caches.
        let prompt = [3u32, 8, 1];
        let draft = tiny().seed(99).build().unwrap();
        assert_eq!(
            model.generate_speculative(&draft, &prompt, 6, 3).unwrap(),
            model.generate(&prompt, 6, &mut Sampler::greedy()).unwrap()
        );
    }

    fn hybrid(layers: usize) -> TransformerLm {
        tiny()
            .n_layers(layers)
            .moe_layers([1])
            .mixers((0..layers).map(|l| {
                if l % 2 == 0 {
                    MixerKind::GatedDelta
                } else {
                    MixerKind::Attention
                }
            }))
            .gated_delta(small_gated_delta())
            .optimizer(Optimizer::adam(1e-2))
            .build()
            .unwrap()
    }

    #[test]
    fn parameter_counts_include_gated_delta() {
        let model = hybrid(4);
        assert_eq!(model.config.parameter_counts(), model.parameter_counts());
        assert_eq!(GatedDeltaConfig::default().num_parameters(1024), 5_847_312);
    }

    #[test]
    fn a_gated_delta_model_trains_on_the_host() {
        let mut model = hybrid(2);
        let batch = [[3u32, 8, 1, 5, 2, 9, 4, 7, 3, 8, 1, 5]];
        let first = model.train_step(&batch).unwrap().total();
        let mut last = first;
        for _ in 0..30 {
            last = model.train_step(&batch).unwrap().total();
        }
        assert!(last < 0.5 * first, "{first} -> {last}");
    }

    /// The Kaze-T-v0.2 layout at toy size: Gated DeltaNet and MLA layers,
    /// one MoE layer and an MTP head with an MLA block.
    fn kaze_tiny() -> TransformerBuilder {
        tiny()
            .n_layers(4)
            .moe_layers([3])
            .mixers((0..4).map(|layer| match layer % 2 {
                0 => MixerKind::GatedDelta,
                _ => MixerKind::Mla,
            }))
            .gated_delta(small_gated_delta())
            .mla(MlaConfig::new(2, 4, 4, 8, 6))
            .mtp(crate::mtp::MtpConfig::new(2, MixerKind::Mla, 0.3))
            .optimizer(Optimizer::adam(1e-2))
    }

    #[test]
    fn a_kaze_tiny_model_round_trips_at_f32_and_bf16() {
        let mut model = kaze_tiny().build().unwrap();
        model.train_step(&[[3u32, 8, 1, 5, 2, 9, 4, 7]]).unwrap();
        let path = std::env::temp_dir().join("rb_kaze_tiny_round_trip.rbw");
        model.save_bin(&path, Precision::F32).unwrap();
        let restored = TransformerLm::load_bin(&path).unwrap();
        assert_eq!(restored.config, model.config);
        assert_eq!(restored.blocks, model.blocks);
        assert_eq!(restored.mtp, model.mtp);

        model.save_bin(&path, Precision::Bf16).unwrap();
        let mut narrow = TransformerLm::load_bin(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(narrow.config, model.config);
        for (narrow, wide) in narrow.params_mut().into_iter().zip(model.params_mut()) {
            for (&n, &w) in narrow.value.data.iter().zip(&wide.value.data) {
                // Eight bits of mantissa, rounded to nearest.
                assert!((n - w).abs() <= w.abs() / 256.0, "{n} vs {w}");
            }
        }

        for error in [
            model.save_bin(&path, Precision::Q8).unwrap_err(),
            model.clone().quantize().unwrap_err(),
            model
                .clone()
                .quantize_4bit(crate::quantized::Codebook::Nf4)
                .unwrap_err(),
        ] {
            assert!(error.to_string().contains("GatedDelta"), "{error}");
        }
        assert!(!path.exists(), "a refused Q8 save wrote nothing");
    }

    #[test]
    fn onnx_export_refuses_a_non_attention_mixer() {
        let model = kaze_tiny().build().unwrap();
        let path = std::env::temp_dir().join("rb_kaze_tiny_refused.onnx");
        let error = model.save_onnx(&path, 8).unwrap_err();
        assert!(error.to_string().contains("GatedDelta"), "{error}");
    }

    #[test]
    fn quantization_refuses_a_non_attention_mixer() {
        let mut model = tiny_mla().build().unwrap();
        let error = model.quantize().unwrap_err();
        assert!(error.to_string().contains("Mla"), "{error}");
        assert!(!model.is_quantized());
    }

    #[test]
    fn quantization_aware_training_refuses_a_non_attention_mixer() {
        let mut model = kaze_tiny().build().unwrap();
        let error = model.quantization_aware(true).unwrap_err();
        assert!(error.to_string().contains("GatedDelta"), "{error}");
    }

    #[test]
    fn lora_refuses_a_non_attention_mixer() {
        let mut model = tiny_mla().build().unwrap();
        let error = model.add_lora(LoraConfig::new(2)).unwrap_err();
        assert!(error.to_string().contains("Mla"), "{error}");
    }

    /// Two steps on the device, read back, against the same two on the host.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_kaze_tiny_model_synced_from_the_device_matches_the_host_or_skips_without_device() {
        if crate::cuda_training::cuda_doctor(0, 8192).is_err() {
            return;
        }
        let mut host = kaze_tiny().mixed_precision(false).build().unwrap();
        let mut device = host.clone();
        device.to_cuda(0, 8192).unwrap();
        let batch = [[3u32, 8, 1, 5, 2, 9, 4, 7], [9, 4, 4, 0, 11, 6, 2, 1]];
        for _ in 0..2 {
            host.train_step(&batch).unwrap();
            device.train_step(&batch).unwrap();
        }
        device.sync_from_device().unwrap();
        let (host_params, device_params) = (host.params_mut(), device.params_mut());
        assert_eq!(host_params.len(), device_params.len());
        for (index, (h, d)) in host_params.into_iter().zip(device_params).enumerate() {
            let moved = h.value.data.iter().zip(&d.value.data);
            for (&h, &d) in moved {
                assert!(
                    (h - d).abs() < 1e-3,
                    "parameter {index}: host {h}, device {d}"
                );
            }
        }
    }

    #[test]
    fn a_hybrid_model_round_trips_through_save_bin() {
        let mut model = hybrid(4);
        let path = std::env::temp_dir().join("rusting_brain_hybrid_round_trip.rbw");
        model.save_bin(&path, Precision::F32).unwrap();
        let restored = TransformerLm::load_bin(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(restored, model);
        let json = serde_json::to_string(&model).unwrap();
        assert_eq!(serde_json::from_str::<TransformerLm>(&json).unwrap(), model);
    }

    #[test]
    fn a_hybrid_decoder_matches_the_training_forward() {
        let model = hybrid(4);
        let ids: Vec<u32> = (0..20).map(|i| (i * 7 + 3) % 24).collect();
        let (expected, _) = model.forward_train(&[&ids[..]]).unwrap();
        let mut caches = model.new_mixer_states();
        for (position, &id) in ids.iter().enumerate() {
            let logits = model.forward_cached(&[id], &mut caches).unwrap();
            for (actual, expected) in logits.data.iter().zip(expected.row(position)) {
                assert!(
                    (actual - expected).abs() < 1e-3,
                    "position {position}: {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn a_forked_hybrid_decoder_continues_identically() {
        assert_forks_continue_independently(&hybrid(4), 1e-4);
    }

    #[test]
    fn listing_attention_everywhere_is_the_default_model() {
        let plain = tiny().build().unwrap();
        let listed = tiny().mixers([MixerKind::Attention; 3]).build().unwrap();
        assert_eq!(plain.blocks, listed.blocks);
    }

    #[test]
    fn unit_scales_change_nothing() {
        let mut plain = tiny().build().unwrap();
        let mut scaled = plain.clone();
        scaled.set_residual_scales(&[1.0; 3]).unwrap();
        let ids = [3u32, 8, 1, 5];

        for _ in 0..2 {
            let a = plain.train_step(&[&ids[..]]).unwrap();
            let b = scaled.train_step(&[&ids[..]]).unwrap();
            assert_eq!(a.total(), b.total());
        }
        for (a, b) in plain.params_mut().iter().zip(scaled.params_mut()) {
            assert_eq!(a.value.data, b.value.data);
        }
    }

    #[test]
    fn an_unused_embedding_row_gets_no_gradient_when_untied() {
        let mut model = tiny().tie_embeddings(false).build().unwrap();
        let ids = [2u32, 4, 6];

        let (logits, cache) = model.forward_train(&[&ids[..]]).unwrap();
        let loss = causal_lm_loss(&logits, &ids).unwrap();
        model.zero_grad();
        model.backward(&cache, &loss.grad_logits).unwrap();

        // Row 23 is never gathered, and an untied head is what writes the rest
        // of the matrix, so this row must be untouched.
        assert!(
            model
                .embedding
                .weight
                .grad
                .row(23)
                .iter()
                .all(|&g| g == 0.0)
        );
        assert!(model.embedding.weight.grad.row(2).iter().any(|&g| g != 0.0));
    }

    #[test]
    fn tied_embeddings_collect_gradients_from_both_ends() {
        let mut model = tiny().tie_embeddings(true).build().unwrap();
        let ids = [2u32, 4, 6];

        let (logits, cache) = model.forward_train(&[&ids[..]]).unwrap();
        let loss = causal_lm_loss(&logits, &ids).unwrap();
        model.zero_grad();
        model.backward(&cache, &loss.grad_logits).unwrap();

        // With tying, the unembedding touches every vocabulary row, including
        // ones the input never used.
        assert!(
            model
                .embedding
                .weight
                .grad
                .row(23)
                .iter()
                .any(|&g| g != 0.0)
        );
    }

    #[test]
    fn a_batched_forward_matches_one_forward_per_sequence() {
        let model = tiny().build().unwrap();
        let sequences: [&[u32]; 2] = [&[3, 8, 1, 5], &[7, 2]];

        let (batched, _) = model.forward_train(&sequences).unwrap();
        let seq_len = 4;

        for (sequence, ids) in sequences.iter().enumerate() {
            let (alone, _) = model.forward_train(&[*ids]).unwrap();
            for position in 0..ids.len() {
                let packed = batched.row((sequence * seq_len) + position);
                for (left, right) in packed.iter().zip(alone.row(position)) {
                    assert!((left - right).abs() < 1e-4, "{left} vs {right}");
                }
            }
        }
    }

    #[test]
    fn a_padded_batch_loss_is_the_mean_over_every_predicted_position() {
        let model = tiny()
            .aux_loss_weight(0.0)
            .router_z_loss_weight(0.0)
            .build()
            .unwrap();
        let sequences: [&[u32]; 2] = [&[3, 8, 1, 5], &[7, 2]];

        let batch = TokenBatch::new(&sequences).unwrap();
        let (logits, _) = model.forward_batch(&batch).unwrap();
        let batched = causal_lm_loss_batch(&logits, &batch).unwrap();

        let mut total = 0.0;
        for ids in sequences {
            let (alone, _) = model.forward_train(&[ids]).unwrap();
            total += causal_lm_loss(&alone, ids).unwrap().loss * (ids.len() - 1) as f32;
        }

        let expected = total / batch.predicted() as f32;
        assert!(
            (batched.loss - expected).abs() < 1e-4,
            "{} vs {expected}",
            batched.loss
        );
    }

    #[test]
    fn a_batched_gradient_is_the_mean_of_the_per_sequence_gradients() {
        let mut model = tiny()
            .aux_loss_weight(0.0)
            .router_z_loss_weight(0.0)
            .build()
            .unwrap();
        let sequences: [&[u32]; 2] = [&[3, 8, 1, 5], &[7, 2, 9, 4]];

        let batch = TokenBatch::new(&sequences).unwrap();
        let (logits, cache) = model.forward_batch(&batch).unwrap();
        let loss = causal_lm_loss_batch(&logits, &batch).unwrap();
        model.zero_grad();
        model.backward(&cache, &loss.grad_logits).unwrap();
        let batched = model.embedding.weight.grad.data.clone();

        let mut summed = vec![0.0f32; batched.len()];
        for ids in sequences {
            let (alone, cache) = model.forward_train(&[ids]).unwrap();
            let loss = causal_lm_loss(&alone, ids).unwrap();
            model.zero_grad();
            model.backward(&cache, &loss.grad_logits).unwrap();
            for (total, one) in summed.iter_mut().zip(&model.embedding.weight.grad.data) {
                *total += one / sequences.len() as f32;
            }
        }

        for (left, right) in batched.iter().zip(&summed) {
            assert!((left - right).abs() < 1e-5, "{left} vs {right}");
        }
    }

    #[test]
    fn a_training_step_lowers_the_loss_on_a_repeated_sequence() {
        let mut model = tiny()
            .optimizer(crate::optimizers::Optimizer::adam(1e-2))
            .build()
            .unwrap();
        let ids = [1u32, 2, 3, 4, 5, 6];

        let first = model.train_step(&[&ids[..]]).unwrap();
        let mut last = first;
        for _ in 0..20 {
            last = model.train_step(&[&ids[..]]).unwrap();
        }

        assert!(
            last.lm_loss < first.lm_loss,
            "loss went from {} to {}",
            first.lm_loss,
            last.lm_loss
        );
        assert!(last.total() >= last.lm_loss);
    }

    #[test]
    fn muon_marks_the_mla_and_gated_delta_matrices_and_trains_a_hybrid() {
        let mut model = tiny()
            .mixers([MixerKind::Mla, MixerKind::GatedDelta, MixerKind::Attention])
            .mla(MlaConfig::new(2, 4, 4, 8, 6))
            .gated_delta(small_gated_delta())
            .optimizer(crate::optimizers::Optimizer::muon(2e-2, 0.0))
            .build()
            .unwrap();
        let Mixer::Mla(mla) = &model.blocks[0].mixer else {
            panic!("layer 0 is MLA")
        };
        assert!(mla.down.weight.hidden_matrix && mla.output.weight.hidden_matrix);
        let Mixer::GatedDelta(layer) = &model.blocks[1].mixer else {
            panic!("layer 1 is Gated DeltaNet")
        };
        assert!(layer.query.weight.hidden_matrix && layer.gate_up.weight.hidden_matrix);
        assert!(!layer.decay.weight.hidden_matrix && !layer.write.weight.hidden_matrix);
        assert!(!layer.conv.hidden_matrix && !layer.decay_bias.hidden_matrix);

        let ids = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let first = model.train_step(&[&ids[..]]).unwrap().lm_loss;
        let mut last = first;
        for _ in 0..40 {
            last = model.train_step(&[&ids[..]]).unwrap().lm_loss;
        }
        assert!(last < first * 0.7, "{first} -> {last}");
    }

    #[test]
    fn muon_trains_the_small_model() {
        let mut model = tiny()
            .optimizer(crate::optimizers::Optimizer::muon(2e-2, 0.0))
            .build()
            .unwrap();
        assert!(!model.embedding.weight.hidden_matrix);
        assert!(model.blocks[0].attention().query.weight.hidden_matrix);
        let FeedForward::Moe(moe) = &model.blocks[1].feed_forward else {
            panic!("layer 1 is MoE")
        };
        assert!(!moe.router.projection.weight.hidden_matrix);
        assert!(moe.experts[0].down.weight.hidden_matrix);
        assert!(moe.shared.as_ref().unwrap().gate.weight.hidden_matrix);
        assert!(!model.blocks[0].attention_norm.weight.hidden_matrix);

        let ids = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let first = model.train_step(&[&ids[..]]).unwrap();
        let mut last = first;
        for _ in 0..50 {
            last = model.train_step(&[&ids[..]]).unwrap();
        }
        assert!(
            last.lm_loss < 0.5 * first.lm_loss,
            "loss went from {} to {}",
            first.lm_loss,
            last.lm_loss
        );
    }

    #[test]
    fn identical_seeds_produce_identical_models() {
        let left = tiny().seed(77).build().unwrap();
        let right = tiny().seed(77).build().unwrap();

        assert_eq!(left, right);
        assert_eq!(
            left.forward_train(&[[1, 2, 3]]).unwrap().0,
            right.forward_train(&[[1, 2, 3]]).unwrap().0
        );
    }

    #[test]
    fn a_binary_snapshot_round_trips_and_is_far_smaller_than_json() {
        let mut model = tiny().seed(5).build().unwrap();
        let dir = std::env::temp_dir();
        let json = dir.join("rusting_brain_size_check.json");
        let f32_path = dir.join("rusting_brain_size_check.f32.rbw");
        let q8_path = dir.join("rusting_brain_size_check.q8.rbw");

        model.save_json(&json).unwrap();
        model.save_bin(&f32_path, Precision::F32).unwrap();
        model.save_bin(&q8_path, Precision::Q8).unwrap();

        let size = |path: &std::path::Path| std::fs::metadata(path).unwrap().len() as f64;
        let (json_size, f32_size, q8_size) = (size(&json), size(&f32_path), size(&q8_path));

        let restored = TransformerLm::load_bin(&f32_path).unwrap();
        assert_eq!(restored, model, "f32 is lossless");
        assert_eq!(
            restored.forward_train(&[[4, 11, 2]]).unwrap().0,
            model.forward_train(&[[4, 11, 2]]).unwrap().0
        );

        let quantized = TransformerLm::load_bin(&q8_path).unwrap();
        assert_eq!(quantized.config, model.config);
        let (left, right) = (
            &quantized.embedding.weight.value,
            &model.embedding.weight.value,
        );
        let scale = right.data.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
        for (a, b) in left.data.iter().zip(&right.data) {
            assert!(
                (a - b).abs() <= scale / 127.0,
                "q8 weight {a} is further than one quantization step from {b}"
            );
        }

        for path in [&json, &f32_path, &q8_path] {
            std::fs::remove_file(path).ok();
        }

        assert!(
            f32_size < json_size / 2.5,
            "f32 {f32_size} should be far under json {json_size}"
        );
        assert!(
            q8_size < json_size / 8.0,
            "q8 {q8_size} should be far under json {json_size}"
        );
    }

    #[test]
    fn a_snapshot_round_trips_and_predicts_identically() {
        let model = tiny().build().unwrap();
        let path = std::env::temp_dir().join("rusting_brain_transformer_round_trip.json");
        model.save_json(&path).unwrap();

        let restored = TransformerLm::load_json(&path).unwrap();
        std::fs::remove_file(&path).ok();

        assert_eq!(restored.config, model.config);
        assert_eq!(restored, model);
        assert!(restored.blocks[0].attention().value.weight.hidden_matrix);
        assert_eq!(
            restored.forward_train(&[[4, 11, 2]]).unwrap().0,
            model.forward_train(&[[4, 11, 2]]).unwrap().0
        );
    }

    #[test]
    fn optimizer_state_round_trips_through_a_file() {
        let mut model = tiny().build().unwrap();
        model.train_step(&[[1, 2, 3, 4]]).unwrap();
        let path = std::env::temp_dir().join("rusting_brain_optimizer_state.bin");
        model.save_optimizer_state(&path).unwrap();

        // A fresh model has the same shapes and zero moments, so anything that
        // comes back non-zero came out of the file.
        let mut restored = tiny().build().unwrap();
        restored.load_optimizer_state(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        assert_eq!(restored.optimizer_step(), model.optimizer_step());
        let mut saved = model.params_mut();
        let mut loaded = restored.params_mut();
        assert_eq!(saved.len(), loaded.len());
        let mut moved = 0.0f32;
        for (from, to) in saved.iter_mut().zip(loaded.iter_mut()) {
            let (first, second) = from.moments().unwrap();
            let (first, second) = (first.clone(), second.clone());
            let (restored_first, restored_second) = to.moments().unwrap();
            assert_eq!(&first, restored_first);
            assert_eq!(&second, restored_second);
            moved += first.data.iter().map(|v| v.abs()).sum::<f32>();
        }
        assert!(moved > 0.0, "a training step should leave non-zero moments");
    }

    #[test]
    fn muon_state_round_trips() {
        let muon = || {
            tiny()
                .optimizer(crate::optimizers::Optimizer::muon(1e-2, 0.1))
                .build()
                .unwrap()
        };
        let mut model = muon();
        model.train_step(&[[1, 2, 3, 4]]).unwrap();
        let path = std::env::temp_dir().join("rusting_brain_muon_state.bin");
        model.save_optimizer_state(&path).unwrap();
        let mut restored = muon();
        restored.load_optimizer_state(&path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(&bytes[..8], b"RBOPT002");

        assert_eq!(restored.optimizer_step(), model.optimizer_step());
        let (mut hidden, mut adam) = (0, 0);
        for (from, to) in model.params_mut().iter_mut().zip(restored.params_mut()) {
            assert_eq!(from.hidden_matrix, to.hidden_matrix);
            let is_hidden = from.hidden_matrix;
            let (first, second) = from.moments().unwrap();
            let (first, second) = (first.clone(), second.clone());
            let (restored_first, restored_second) = to.moments().unwrap();
            assert_eq!(&first, restored_first);
            assert_eq!(&second, restored_second);
            if is_hidden {
                assert!(second.data.iter().all(|&v| v == 0.0));
                hidden += 1;
            } else {
                adam += 1;
            }
        }
        assert!(hidden > 0 && adam > 0);
    }

    #[test]
    fn bf16_muon_momentum_refuses_a_host_or_non_muon_model() {
        let mut adam = tiny().build().unwrap();
        assert!(matches!(
            adam.set_bf16_muon_momentum(true),
            Err(NetworkError::InvalidConfig(_))
        ));
        let mut host = tiny()
            .optimizer(crate::optimizers::Optimizer::muon(1e-2, 0.1))
            .build()
            .unwrap();
        assert!(matches!(
            host.set_bf16_muon_momentum(true),
            Err(NetworkError::InvalidConfig(_))
        ));
    }

    #[test]
    fn an_rbopt001_file_still_loads() {
        let mut model = tiny().build().unwrap();
        model.train_step(&[[1, 2, 3, 4]]).unwrap();
        // The 5.x writer, byte for byte.
        let mut bytes = b"RBOPT001".to_vec();
        let step = model.optimizer_step() as u64;
        let mut params = model.params_mut();
        bytes.extend((params.len() as u64).to_le_bytes());
        bytes.extend(step.to_le_bytes());
        let mut expected = Vec::new();
        for param in params.iter_mut() {
            let (first, second) = param.moments().unwrap();
            bytes.extend((first.rows as u64).to_le_bytes());
            bytes.extend((first.cols as u64).to_le_bytes());
            for matrix in [first, second] {
                bytes.extend(matrix.data.iter().flat_map(|v| v.to_le_bytes()));
            }
            expected.push((first.clone(), second.clone()));
        }
        let path = std::env::temp_dir().join("rusting_brain_rbopt001.bin");
        std::fs::write(&path, &bytes).unwrap();
        let mut restored = tiny().build().unwrap();
        restored.load_optimizer_state(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(restored.optimizer_step(), step as usize);
        for (param, (first, second)) in restored.params_mut().iter_mut().zip(&expected) {
            let (a, b) = param.moments().unwrap();
            assert_eq!(a, first);
            assert_eq!(b, second);
        }
    }

    #[test]
    fn a_snapshot_survives_a_training_step() {
        let mut model = tiny().build().unwrap();
        model.train_step(&[[1, 2, 3, 4]]).unwrap();

        let json = serde_json::to_string(&model).unwrap();
        let restored: TransformerLm = serde_json::from_str(&json).unwrap();

        assert_eq!(restored, model);
    }

    #[test]
    fn a_sequence_past_the_maximum_is_rejected() {
        let model = tiny().max_seq_len(4).build().unwrap();

        assert!(matches!(
            model.forward_train(&[[1, 2, 3, 4, 5]]),
            Err(NetworkError::SequenceTooLong { length: 5, .. })
        ));
    }

    #[test]
    fn a_cached_decode_past_the_maximum_is_rejected() {
        let model = tiny().max_seq_len(3).build().unwrap();
        let mut caches = model.new_mixer_states();
        model.forward_cached(&[1, 2, 3], &mut caches).unwrap();

        assert!(matches!(
            model.forward_cached(&[4], &mut caches),
            Err(NetworkError::SequenceTooLong { length: 4, .. })
        ));
    }

    /// The whole adapter workflow on a model with both dense and routed
    /// layers: attaching changes nothing, training moves only the adapters,
    /// the adapter file round-trips, and merging keeps the predictions.
    #[test]
    fn a_lora_adapter_trains_saves_and_merges() {
        let batch = TokenBatch::new(&[[1u32, 2, 3, 4]]).unwrap();
        let mut model = tiny().build().unwrap();
        let base_logits = model.forward_batch(&batch).unwrap().0;
        let base_params = model.parameter_counts().total;

        model.add_lora(LoraConfig::new(4).alpha(8.0)).unwrap();
        assert_eq!(model.forward_batch(&batch).unwrap().0, base_logits);
        // A rank-4 adapter over a 16-wide toy model is not the fraction it
        // would be over a real one, but it is still strictly less than the
        // model, and it is all the optimizer touches.
        let trainable = model.trainable_parameters();
        assert!(trainable > 0 && trainable < base_params, "{trainable}");

        let base_embedding = model.embedding.weight.value.clone();
        model.zero_grad();
        model.train_step_batch(&batch).unwrap();
        model.step(1.0);

        // The frozen half did not move; the adapted half did.
        assert_eq!(model.embedding.weight.value, base_embedding);
        let adapted = model.forward_batch(&batch).unwrap().0;
        assert_ne!(adapted, base_logits);

        let directory = std::env::temp_dir().join("rusting_brain_lora_test");
        std::fs::create_dir_all(&directory).unwrap();
        let adapter = directory.join("adapter.rbl");
        model.save_lora(&adapter).unwrap();

        // A fresh base model plus the adapter file predicts what the trained
        // model predicts.
        let mut restored = tiny().build().unwrap();
        restored.add_lora(LoraConfig::new(4).alpha(8.0)).unwrap();
        restored.load_lora(&adapter).unwrap();
        assert_eq!(restored.forward_batch(&batch).unwrap().0, adapted);

        // A rank the file does not hold is refused rather than half-loaded.
        let mut wrong = tiny().build().unwrap();
        wrong.add_lora(LoraConfig::new(2)).unwrap();
        assert!(wrong.load_lora(&adapter).is_err());

        // A full snapshot carries base and adapters, and comes back adapted.
        let snapshot = directory.join("adapted.rbw");
        model.save_bin(&snapshot, Precision::F32).unwrap();
        let reloaded = TransformerLm::load_bin(&snapshot).unwrap();
        assert!(reloaded.has_lora());
        assert_eq!(reloaded.forward_batch(&batch).unwrap().0, adapted);

        model.merge_lora().unwrap();
        assert!(!model.has_lora());
        assert_eq!(model.trainable_parameters(), base_params);
        for (merged, expected) in model
            .forward_batch(&batch)
            .unwrap()
            .0
            .data
            .iter()
            .zip(&adapted.data)
        {
            assert!((merged - expected).abs() < 1e-4, "{merged} vs {expected}");
        }

        std::fs::remove_dir_all(&directory).ok();
    }

    /// A JSON snapshot carries the adapters and the configuration, but not the
    /// frozen flags, so loading has to put them back.
    #[test]
    fn a_json_snapshot_restores_the_frozen_base() {
        let directory = std::env::temp_dir().join("rusting_brain_lora_json_test");
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("adapted.json");

        let mut model = tiny().build().unwrap();
        model.add_lora(LoraConfig::new(4)).unwrap();
        model.save_json(&path).unwrap();

        let mut restored = TransformerLm::load_json(&path).unwrap();
        assert!(restored.has_lora());
        assert!(restored.embedding.weight.is_frozen());
        assert_eq!(
            restored.trainable_parameters(),
            model.trainable_parameters()
        );

        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn an_invalid_configuration_is_rejected_before_allocation() {
        assert!(tiny().heads(4, 3, 4).build().is_err());
        assert!(tiny().heads(4, 2, 5).build().is_err());
        assert!(tiny().moe_layers([9]).build().is_err());
        assert!(tiny().experts(2, 4).build().is_err());
    }

    fn mor_config() -> MorConfig {
        MorConfig {
            shares: vec![0.5, 0.5],
            threshold_momentum: 0.99,
            aux_weight: 0.0,
            alpha: 0.1,
            exited: ExitedRows::Hidden,
            gate: GateForm::Plain,
        }
    }

    /// A Gated DeltaNet and a window block, a loop of the same pair with a MoE
    /// feed-forward in its window block run three times, then a coda pair.
    fn routed_with(mor: MorConfig) -> TransformerLm {
        routed_builder(mor).build().unwrap()
    }

    fn routed_builder(mor: MorConfig) -> TransformerBuilder {
        use MixerKind::{Attention as A, GatedDelta as G};
        tiny()
            .d_model(32)
            .heads(4, 2, 8)
            .n_layers(6)
            .mixers([G, A, G, A, G, A])
            .gated_delta(small_gated_delta())
            .attention_window(Some(4))
            .moe_layers([3])
            .looping(LoopConfig {
                start: 2,
                len: 2,
                count: 3,
            })
            .mor(mor)
    }

    /// [`routed_builder`] with MLA in place of the first loop block's Gated
    /// DeltaNet: MLA inside the routed loop.
    fn routed_mla_builder(mor: MorConfig) -> TransformerBuilder {
        use MixerKind::{Attention as A, GatedDelta as G, Mla as M};
        routed_builder(mor)
            .mixers([G, A, M, A, G, A])
            .mla(MlaConfig::new(2, 4, 4, 8, 6))
    }

    fn routed() -> TransformerLm {
        routed_with(mor_config())
    }

    fn routed_ids() -> Vec<u32> {
        vec![3, 8, 1, 5, 2, 9, 4, 7, 11, 6, 0, 13]
    }

    fn active_counts(cache: &TransformerCache) -> Vec<usize> {
        cache
            .depth_active()
            .iter()
            .map(|active| active.iter().filter(|&&a| a).count())
            .collect()
    }

    /// Thresholds at the batch's own quantiles: half the candidates stop at
    /// each routed pass.
    fn settle_thresholds(model: &mut TransformerLm, batch: &TokenBatch) {
        let (_, cache) = model.forward_batch(batch).unwrap();
        let quantiles: Vec<f32> = cache.depth[1..]
            .iter()
            .map(|pass| pass.quantile.unwrap())
            .collect();
        model.set_depth_thresholds(&quantiles).unwrap();
    }

    #[test]
    fn mor_needs_a_loop_of_at_least_two_passes() {
        let looped = |count| {
            tiny().n_layers(4).moe_layers([]).looping(LoopConfig {
                start: 1,
                len: 2,
                count,
            })
        };
        assert!(tiny().mor(mor_config()).build().is_err());
        assert!(looped(1).mor(mor_config()).build().is_err());
        assert!(looped(4).mor(mor_config()).build().is_err());
        assert!(looped(2).mor(mor_config()).build().is_ok());
        let no_share = MorConfig {
            shares: vec![0.0, 0.5],
            ..mor_config()
        };
        assert!(looped(3).mor(no_share).build().is_err());
        let mla = looped(3)
            .mixers([
                MixerKind::Attention,
                MixerKind::Mla,
                MixerKind::Attention,
                MixerKind::Attention,
            ])
            .mla(MlaConfig::new(2, 4, 4, 8, 6))
            .mor(mor_config());
        assert!(mla.build().is_ok());

        let mut model = looped(3).mor(mor_config()).build().unwrap();
        assert_eq!(
            (model.depth_routers.len(), model.depth_thresholds.len()),
            (3, 2)
        );
        assert_eq!(model.config.parameter_counts(), model.parameter_counts());
        assert!(model.set_loop_count(1).is_err());
        assert!(model.set_loop_count(2).is_ok());
        assert!(model.set_depth_policy(DepthPolicy::Fixed(3)).is_err());
        assert!(model.set_depth_policy(DepthPolicy::Fixed(2)).is_ok());
        assert!(model.check_host_only("XLA").is_err());
    }

    #[test]
    fn mor_config_round_trips_through_json() {
        let config = MorConfig {
            exited: ExitedRows::Hidden,
            gate: GateForm::AboveThreshold,
            ..mor_config()
        };
        let json = serde_json::to_string(&config).unwrap();
        assert_eq!(serde_json::from_str::<MorConfig>(&json).unwrap(), config);
        // A config written before the two fields reads as the defaults.
        let old = r#"{"shares":[0.5,0.5],"threshold_momentum":0.99,"aux_weight":0.0,"alpha":0.1}"#;
        let read: MorConfig = serde_json::from_str(old).unwrap();
        assert_eq!(
            (read.exited, read.gate),
            (ExitedRows::Visible, GateForm::Plain)
        );
    }

    /// Under `Visible` a row not active at a pass enters every loop block of
    /// it with the pass's input, so it is a key and a state write of its
    /// frozen stream; only active rows take the gated output.
    #[test]
    fn a_read_only_row_is_a_key_from_its_frozen_stream() {
        let mut model = routed_with(MorConfig {
            exited: ExitedRows::Visible,
            ..mor_config()
        });
        let ids = routed_ids();
        let batch = TokenBatch::new(&[&ids[..]]).unwrap();
        settle_thresholds(&mut model, &batch);
        let (logits, cache) = model.forward_batch_with(&batch, false).unwrap();
        assert_eq!(active_counts(&cache), [12, 6, 3]);
        let active: Vec<Vec<bool>> = cache.depth_active().iter().map(|a| a.to_vec()).collect();

        let layout = crate::batch::Layout::single(ids.len());
        let mut hidden = model.embedding.forward(&ids).unwrap();
        for block in &model.blocks[0..2] {
            hidden = block.forward_train(&hidden, layout, 0).unwrap().0;
        }
        for (pass, active) in active.iter().enumerate() {
            let mut looped = hidden.clone();
            for block in &model.blocks[2..4] {
                for row in (0..ids.len()).filter(|&row| !active[row]) {
                    looped.row_mut(row).copy_from_slice(hidden.row(row));
                }
                looped = block.forward_train(&looped, layout, pass).unwrap().0;
            }
            let scores = model.depth_routers[pass].forward(&hidden);
            for row in (0..ids.len()).filter(|&row| active[row]) {
                let gate = 0.1 / (1.0 + (-scores.data[row]).exp());
                for (h, o) in hidden.row_mut(row).iter_mut().zip(looped.row(row)) {
                    *h += gate * o;
                }
            }
        }
        for block in &model.blocks[4..6] {
            hidden = block.forward_train(&hidden, layout, 0).unwrap().0;
        }
        let expected = model.head_forward(&model.final_norm.forward(&hidden));
        for (a, b) in logits.data.iter().zip(&expected.data) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }

        // The same weights with the exited rows hidden give other logits.
        let mut hidden_model = model.clone();
        hidden_model.config.mor.as_mut().unwrap().exited = ExitedRows::Hidden;
        let (other, _) = hidden_model.forward_batch_with(&batch, false).unwrap();
        let moved = other
            .data
            .iter()
            .zip(&logits.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(moved > 1e-4, "{moved}");
    }

    /// Under `Visible`, with either gate form, the gradient through the
    /// read-only rows' keys, values and state writes reaches their frozen
    /// stream and the blocks before the loop.
    #[test]
    fn the_read_only_gradient_matches_finite_differences() {
        for (gate, mla) in [
            (GateForm::Plain, false),
            (GateForm::AboveThreshold, false),
            (GateForm::Plain, true),
        ] {
            let mor = MorConfig {
                alpha: 1.0,
                exited: ExitedRows::Visible,
                gate,
                ..mor_config()
            };
            let mut model = if mla {
                routed_mla_builder(mor).build().unwrap()
            } else {
                routed_with(mor)
            };
            let ids = routed_ids();
            let batch = TokenBatch::new(&[&ids[..]]).unwrap();
            settle_thresholds(&mut model, &batch);
            let readout: Vec<f32> = (0..ids.len() * 24)
                .map(|i| ((i * 37 % 17) as f32 - 8.0) / 8.0)
                .collect();
            let run = |probe: &TransformerLm| {
                let (logits, cache) = probe.forward_batch_with(&batch, false).unwrap();
                let active: Vec<Vec<bool>> =
                    cache.depth_active().iter().map(|a| a.to_vec()).collect();
                let loss: f64 = logits
                    .data
                    .iter()
                    .zip(&readout)
                    .map(|(&x, &w)| f64::from(x) * f64::from(w))
                    .sum();
                (loss, cache, active)
            };
            let (_, cache, selected) = run(&model);
            assert!(cache.depth[1].read_only.contains(&true), "{gate:?}");
            assert!(cache.depth[2].read_only.contains(&true), "{gate:?}");
            assert_eq!(
                cache.depth[1].shift != 0.0,
                gate == GateForm::AboveThreshold
            );
            model.zero_grad();
            let grad = Matrix::from_vec(ids.len(), 24, readout.clone());
            model.backward(&cache, &grad).unwrap();

            let epsilon = 1e-3;
            type Probe = fn(&mut TransformerLm) -> &mut Param;
            let mut probes: Vec<(&str, Probe)> = vec![
                ("router 2", |m| &mut m.depth_routers[1].weight),
                ("router 3", |m| &mut m.depth_routers[2].weight),
                ("first looped block's norm", |m| {
                    &mut m.blocks[2].attention_norm.weight
                }),
                ("looped key", |m| {
                    &mut m.blocks[3].attention_mut().key.weight
                }),
                ("prelude attention output", |m| {
                    &mut m.blocks[1].attention_mut().output.weight
                }),
                // Not the embedding: its probe misses by a few percent on the
                // Hidden model too, a nonlinearity of this shape.
                ("prelude norm", |m| &mut m.blocks[0].attention_norm.weight),
            ];
            if mla {
                // A read-only row's latent and rope key, from its frozen
                // stream, are keys and values of the looped MLA block.
                probes.push(
                    ("looped MLA latent down", |m| match &mut m.blocks[2].mixer {
                        Mixer::Mla(layer) => &mut layer.down.weight,
                        _ => unreachable!(),
                    }),
                );
                probes.push(("looped MLA rope key", |m| match &mut m.blocks[2].mixer {
                    Mixer::Mla(layer) => &mut layer.rope_key.weight,
                    _ => unreachable!(),
                }));
            }
            for (label, param) in probes {
                let analytic = param(&mut model).grad.data.clone();
                for (index, &analytic) in analytic.iter().enumerate().take(8) {
                    let mut probe = model.clone();
                    param(&mut probe).value.data[index] += epsilon;
                    let (high, _, high_selected) = run(&probe);
                    param(&mut probe).value.data[index] -= 2.0 * epsilon;
                    let (low, _, low_selected) = run(&probe);
                    assert_eq!((&high_selected, &low_selected), (&selected, &selected));
                    let numeric = ((high - low) / (2.0 * f64::from(epsilon))) as f32;
                    assert!(
                        (analytic - numeric).abs() < 2e-3 + 1e-2 * numeric.abs(),
                        "{gate:?} {label} {index}: {analytic} vs {numeric}"
                    );
                }
                assert!(
                    analytic[..8].iter().any(|&g| g.abs() > 2e-2),
                    "{gate:?} {label} has no gradient {:?}",
                    &analytic[..8]
                );
            }
        }
    }

    /// Under `AboveThreshold` a row just above `tau_r` takes almost none of
    /// the pass; under `Plain` it takes `tau_r` of it.
    #[test]
    fn above_threshold_is_continuous_at_tau() {
        for gate in [GateForm::AboveThreshold, GateForm::Plain] {
            let mut model = routed_with(MorConfig {
                exited: ExitedRows::Visible,
                gate,
                ..mor_config()
            });
            let ids = routed_ids();
            let batch = TokenBatch::new(&[&ids[..]]).unwrap();
            let (_, cache) = model.forward_batch_with(&batch, false).unwrap();
            let row = 5;
            let tau = cache.depth[1].gates[row] - 1e-6;
            // Pass 3 takes no row, so pass 2's change is the stream's.
            model.set_depth_thresholds(&[tau, 1.0]).unwrap();
            let (_, cache) = model.forward_batch_with(&batch, false).unwrap();
            assert!(cache.depth[1].active[row], "{gate:?}");
            let change = cache.depth[2]
                .input
                .row(row)
                .iter()
                .zip(cache.depth[1].input.row(row))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            match gate {
                GateForm::AboveThreshold => assert!(change < 1e-5, "{change}"),
                GateForm::Plain => assert!(change > 1e-3, "{change}"),
            }
        }
    }

    #[test]
    fn above_threshold_refuses_forced_and_random_depths() {
        let mut model = routed_with(MorConfig {
            gate: GateForm::AboveThreshold,
            ..mor_config()
        });
        assert!(model.set_depth_policy(DepthPolicy::Fixed(2)).is_err());
        assert!(model.set_depth_policy(DepthPolicy::Random(7)).is_err());
        assert!(model.set_depth_policy(DepthPolicy::TopK).is_ok());
        assert!(model.set_depth_policy(DepthPolicy::Threshold).is_ok());
        let mut plain = routed();
        assert!(plain.set_depth_policy(DepthPolicy::Fixed(2)).is_ok());
        assert!(plain.set_depth_policy(DepthPolicy::Random(7)).is_ok());
    }

    #[test]
    fn a_token_at_every_pass_adds_the_gated_loop_output() {
        let mut model = routed();
        model.set_depth_policy(DepthPolicy::Fixed(3)).unwrap();
        let ids = routed_ids();
        let (logits, _) = model.forward_train(&[&ids[..]]).unwrap();

        // H <- H + g_r * L_r(H) from the plain blocks, pass by pass.
        let layout = crate::batch::Layout::single(ids.len());
        let mut hidden = model.embedding.forward(&ids).unwrap();
        for block in &model.blocks[0..2] {
            hidden = block.forward_train(&hidden, layout, 0).unwrap().0;
        }
        for pass in 0..3 {
            let mut looped = hidden.clone();
            for block in &model.blocks[2..4] {
                looped = block.forward_train(&looped, layout, pass).unwrap().0;
            }
            let scores = model.depth_routers[pass].forward(&hidden);
            for (row, score) in scores.data.iter().enumerate() {
                let gate = 0.1 / (1.0 + (-score).exp());
                for (h, o) in hidden.row_mut(row).iter_mut().zip(looped.row(row)) {
                    *h += gate * o;
                }
            }
        }
        for block in &model.blocks[4..6] {
            hidden = block.forward_train(&hidden, layout, 0).unwrap().0;
        }
        let expected = model.head_forward(&model.final_norm.forward(&hidden));
        for (a, b) in logits.data.iter().zip(&expected.data) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn an_absent_token_is_left_alone_and_unseen() {
        let model = routed();
        let ids = routed_ids();
        let (_, cache) = model.forward_train(&[&ids[..]]).unwrap();
        assert_eq!(active_counts(&cache), [12, 6, 3]);
        // A token that skips pass 2 leaves it exactly as it entered.
        let (second, third) = (&cache.depth[1], &cache.depth[2]);
        for row in (0..ids.len()).filter(|&row| !second.active[row]) {
            assert_eq!(second.input.row(row), third.input.row(row));
        }

        // Nothing another token reads at a pass depends on an absent one,
        // here two in mid-sequence inside each other's window.
        let hidden = second.input.clone();
        let mut active = vec![true; ids.len()];
        (active[3], active[5]) = (false, false);
        let (output, ..) = model
            .loop_pass(&hidden, ids.len(), &active, &[], 1, None, None)
            .unwrap();
        let mut changed = hidden.clone();
        for row in [3, 5] {
            changed
                .row_mut(row)
                .iter_mut()
                .for_each(|x| *x = -2.0 * *x + 1.0);
        }
        let (other, ..) = model
            .loop_pass(&changed, ids.len(), &active, &[], 1, None, None)
            .unwrap();
        for row in (0..ids.len()).filter(|&row| active[row]) {
            assert_eq!(output.row(row), other.row(row), "row {row}");
        }
    }

    #[test]
    fn routed_decoding_matches_the_batch_pass() {
        let mut model = routed();
        let ids = routed_ids();
        let batch = TokenBatch::new(&[&ids[..]]).unwrap();
        settle_thresholds(&mut model, &batch);
        let (expected, cache) = model.forward_batch_with(&batch, false).unwrap();
        assert_eq!(active_counts(&cache), [12, 6, 3]);

        let close = |actual: &[f32], row: usize| {
            for (a, b) in actual.iter().zip(expected.row(row)) {
                assert!((a - b).abs() < 1e-4, "row {row}: {a} vs {b}");
            }
        };
        let mut states = model.new_mixer_states();
        for (row, &id) in ids.iter().enumerate() {
            close(
                model.forward_cached(&[id], &mut states).unwrap().row(0),
                row,
            );
        }
        // A prefill and a second chunk take the same depths.
        let mut states = model.new_mixer_states();
        let first = model.forward_cached(&ids[..5], &mut states).unwrap();
        let rest = model.forward_cached(&ids[5..], &mut states).unwrap();
        for row in 0..ids.len() {
            let logits = if row < 5 {
                first.row(row)
            } else {
                rest.row(row - 5)
            };
            close(logits, row);
        }
    }

    #[test]
    fn cached_decoding_matches_the_batch_forward() {
        for exited in [ExitedRows::Hidden, ExitedRows::Visible] {
            for mla in [false, true] {
                cached_decoding_matches_the_batch_forward_with(exited, mla);
            }
        }
    }

    fn cached_decoding_matches_the_batch_forward_with(exited: ExitedRows, mla: bool) {
        let (mut model, memory) = routed_memory_of(exited, mla);
        let ids = routed_ids();
        let batch = TokenBatch::new(&[&ids[..]]).unwrap();
        let read = memory_rows(&memory, &batch);
        assert!(read.data.iter().any(|&x| x != 0.0));
        let (_, cache) = model.forward_batch_memory(&batch, &read).unwrap();
        let quantiles: Vec<f32> = cache.depth[1..]
            .iter()
            .map(|pass| pass.quantile.unwrap())
            .collect();
        model.set_depth_thresholds(&quantiles).unwrap();
        let (expected, cache) = model
            .forward_batch_inner(&batch, false, Some(&read))
            .unwrap();
        assert_eq!(active_counts(&cache), [12, 6, 3], "{exited:?}");
        // Under Visible pass 3 reads the tokens that stopped at pass 2.
        assert_eq!(
            cache.depth[2].read_only.is_empty(),
            exited == ExitedRows::Hidden
        );
        let close = |actual: &[f32], row: usize| {
            for (a, b) in actual.iter().zip(expected.row(row)) {
                assert!((a - b).abs() < 1e-4, "{exited:?} row {row}: {a} vs {b}");
            }
        };

        // A memory model needs its memory to decode.
        assert!(model.decoder().feed(&ids[..1]).is_err());
        let mut decoder = model.decoder_memory(&memory);
        for (row, &id) in ids.iter().enumerate() {
            decoder.feed(&[id]).unwrap();
            close(decoder.logits().unwrap(), row);
        }
        // Six tokens stop after one pass, three after two, three run all.
        assert_eq!(decoder.depth_counts(), [6, 3, 3]);

        // A prefill and a second chunk carry the earlier tokens into the
        // memory rows and take the same depths.
        let mut decoder = model.decoder_memory(&memory);
        decoder.feed(&ids[..5]).unwrap();
        close(decoder.logits().unwrap(), 4);
        decoder.feed(&ids[5..]).unwrap();
        close(decoder.logits().unwrap(), ids.len() - 1);
        assert_eq!(decoder.depth_counts(), [6, 3, 3]);

        // Generation reads the memory too: its first id is the batch's
        // greedy choice after the prompt.
        let generated = model
            .generate_memory(&memory, &ids, 3, &mut crate::Sampler::greedy())
            .unwrap();
        let last = expected.row(ids.len() - 1);
        let best = (0..last.len())
            .max_by(|&a, &b| last[a].total_cmp(&last[b]))
            .unwrap();
        assert_eq!(generated[0], best as u32);
        assert!(
            model
                .generate(&ids, 3, &mut crate::Sampler::greedy())
                .is_err()
        );
    }

    /// Kaze-T's layout in miniature: three prelude blocks, a loop of four
    /// run up to three times, three coda blocks.
    fn kaze_mini(exited: ExitedRows) -> TransformerLm {
        use MixerKind::{Attention as A, GatedDelta as G};
        tiny()
            .n_layers(10)
            .mixers([G, A, G, A, G, A, G, A, G, A])
            .gated_delta(small_gated_delta())
            .moe_layers([])
            .looping(LoopConfig {
                start: 3,
                len: 4,
                count: 3,
            })
            .mor(MorConfig {
                exited,
                ..mor_config()
            })
            .build()
            .unwrap()
    }

    /// A token of depth `d` runs ten full block passes and the loop's four
    /// blocks `d - 1` more times; under `Visible` it also writes into the
    /// four loop mixers of each of the `3 - d` passes it skipped.
    #[test]
    fn a_token_that_leaves_runs_ten_block_passes() {
        for exited in [ExitedRows::Hidden, ExitedRows::Visible] {
            let mut model = kaze_mini(exited);
            let ids = routed_ids();
            settle_thresholds(&mut model, &TokenBatch::new(&[&ids[..]]).unwrap());
            let mut decoder = model.decoder();
            let mut depths = Vec::new();
            for &id in &ids {
                let (before, counts) = (BLOCK_ROWS.get(), decoder.depth_counts().to_vec());
                let written = WRITE_ROWS.get();
                decoder.feed(&[id]).unwrap();
                let passes = BLOCK_ROWS.get() - before;
                let writes = WRITE_ROWS.get() - written;
                let depth = 1
                    + (0..3)
                        .find(|&d| decoder.depth_counts()[d] != counts[d])
                        .unwrap();
                assert_eq!(passes, 10 + 4 * (depth - 1), "a token of depth {depth}");
                let skipped = match exited {
                    ExitedRows::Visible => 4 * (3 - depth),
                    ExitedRows::Hidden => 0,
                };
                assert_eq!(writes, skipped, "{exited:?}, a token of depth {depth}");
                depths.push(depth);
            }
            assert!(depths.contains(&1) && depths.contains(&3), "{depths:?}");
            assert_eq!(decoder.depth_counts().iter().sum::<usize>(), ids.len());

            // Pass `r`'s attention holds one entry per token that took it
            // (every token under `Visible`), and every state still counts
            // every position.
            for pass in 0..3 {
                let present = match exited {
                    ExitedRows::Visible => ids.len(),
                    ExitedRows::Hidden => depths.iter().filter(|&&d| d > pass).count(),
                };
                for state in &decoder.caches[3 + 4 * pass..3 + 4 * (pass + 1)] {
                    assert_eq!(state.len(), ids.len());
                    if let MixerState::Attention(cache) = state {
                        assert_eq!(cache.stored(), present, "{exited:?} pass {pass}");
                    }
                }
            }
        }
    }

    #[test]
    fn self_speculative_output_equals_greedy_on_a_routed_model() {
        use MixerKind::{Attention as A, GatedDelta as G};
        let mut model = tiny()
            .vocab_size(6)
            .d_model(32)
            .heads(4, 2, 8)
            .n_layers(6)
            .mixers([G, A, G, A, G, A])
            .gated_delta(small_gated_delta())
            .attention_window(Some(4))
            .moe_layers([3])
            .looping(LoopConfig {
                start: 2,
                len: 2,
                count: 3,
            })
            .mor(mor_config())
            .mtp(crate::mtp::MtpConfig::new(3, MixerKind::Attention, 0.3))
            .build()
            .unwrap();
        let ids: Vec<u32> = routed_ids().iter().map(|id| id % 6).collect();
        settle_thresholds(&mut model, &TokenBatch::new(&[&ids[..]]).unwrap());
        let (mut drafted, mut accepted) = (0, 0);
        for seed in 0..12u32 {
            let prompt: Vec<u32> = (0..1 + seed % 7).map(|i| (seed * 5 + i * 3) % 6).collect();
            let greedy = model
                .generate(&prompt, 12, &mut crate::Sampler::greedy())
                .unwrap();
            let (output, d, a) = model.self_speculative(&prompt, 12, None).unwrap();
            assert_eq!(output, greedy, "prompt {prompt:?}");
            (drafted, accepted) = (drafted + d, accepted + a);
        }
        assert!(accepted < drafted, "{accepted} of {drafted}");
    }

    /// A rejected draft on a windowed host model cuts the caches back: they
    /// keep `window - 1 + depth` positions, so no round feeds the context
    /// again. The trunk runs at most the prompt, every draft and one own
    /// token a round.
    #[test]
    fn a_windowed_self_speculative_rollback_stays_in_the_cache() {
        use MixerKind::Attention as A;
        let model = tiny()
            .vocab_size(6)
            .d_model(32)
            .heads(4, 2, 8)
            .n_layers(3)
            .mixers([A, A, A])
            .moe_layers(Vec::<usize>::new())
            .max_seq_len(64)
            .attention_window(Some(4))
            .mtp(crate::mtp::MtpConfig::new(3, MixerKind::Attention, 0.3))
            .build()
            .unwrap();
        let prompt: Vec<u32> = (0..24).map(|i| (i * 5 + 1) % 6).collect();
        let greedy = model
            .generate(&prompt, 16, &mut crate::Sampler::greedy())
            .unwrap();
        let before = BLOCK_ROWS.get();
        let (output, drafted, accepted) = model.self_speculative(&prompt, 16, None).unwrap();
        let rows = BLOCK_ROWS.get() - before;
        assert_eq!(output, greedy);
        assert!(accepted < drafted, "{accepted} of {drafted}");
        let bound = 3 * (prompt.len() + drafted + 16 - accepted);
        assert!(
            rows <= bound,
            "{rows} block rows, at most {bound} without a re-prefill"
        );
    }

    #[test]
    fn the_threshold_follows_the_quantile() {
        let mut model = routed();
        let ids = routed_ids();
        let step = |model: &mut TransformerLm, training: bool| {
            let batch = TokenBatch::new(&[&ids[..]]).unwrap();
            let (logits, cache) = model.forward_batch_with(&batch, training).unwrap();
            let loss = causal_lm_loss(&logits, &ids).unwrap();
            model.zero_grad();
            model.backward(&cache, &loss.grad_logits).unwrap();
            cache
        };
        // The median of the gates of the tokens that took the pass before.
        let medians = |cache: &TransformerCache| -> Vec<f32> {
            (1..3)
                .map(|pass| {
                    let mut gates: Vec<f32> = (0..ids.len())
                        .filter(|&row| cache.depth[pass - 1].active[row])
                        .map(|row| cache.depth[pass].gates[row])
                        .collect();
                    gates.sort_by(f32::total_cmp);
                    let n = gates.len();
                    (gates[n / 2 - 1] + gates[n / 2]) / 2.0
                })
                .collect()
        };

        // Warm-up: the threshold is the batch quantile itself.
        let cache = step(&mut model, true);
        assert_eq!(model.depth_thresholds, medians(&cache));
        assert_eq!(model.depth_updates, 1);

        // Past it, a running average with the configured momentum.
        model.depth_updates = THRESHOLD_WARMUP;
        model.depth_thresholds = vec![0.0, 0.0];
        let cache = step(&mut model, true);
        let expected: Vec<f32> = medians(&cache).iter().map(|q| 0.01 * q).collect();
        for (a, b) in model.depth_thresholds.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-7, "{a} vs {b}");
        }
        assert_eq!(model.depth_updates, THRESHOLD_WARMUP + 1);

        // Evaluation reads the thresholds and leaves them alone.
        let before = model.depth_thresholds.clone();
        step(&mut model, false);
        assert_eq!(model.depth_thresholds, before);
        model
            .evaluate(&TokenBatch::new(&[&ids[..]]).unwrap())
            .unwrap();
        assert_eq!(model.depth_thresholds, before);

        // Thresholds, warm-up count and routers survive a checkpoint.
        let path = std::env::temp_dir().join(format!("mor_{}.rbw", std::process::id()));
        model.save_bin(&path, Precision::F32).unwrap();
        let restored = TransformerLm::load_bin(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(restored == model);
        assert_eq!(restored.depth_updates, model.depth_updates);
    }

    #[test]
    fn shares_hold_on_a_fixed_batch() {
        let mut model = routed();
        let sequences: Vec<Vec<u32>> = (0..4)
            .map(|s| (0..8).map(|t| ((s * 7 + t * 5) % 24) as u32).collect())
            .collect();
        let batch = TokenBatch::new(&sequences).unwrap();
        let (_, cache) = model.forward_batch(&batch).unwrap();
        assert_eq!(active_counts(&cache), [32, 16, 8]);

        // Thresholds at those quantiles select the same shares at inference.
        settle_thresholds(&mut model, &batch);
        let (_, cache) = model.forward_batch_with(&batch, false).unwrap();
        assert_eq!(active_counts(&cache), [32, 16, 8]);

        // TopK takes the share of each sequence, and only in training.
        model.set_depth_policy(DepthPolicy::TopK).unwrap();
        let (_, cache) = model.forward_batch(&batch).unwrap();
        for (pass, per_sequence) in [(1, 4), (2, 2)] {
            for active in cache.depth[pass].active.chunks(8) {
                assert_eq!(active.iter().filter(|&&a| a).count(), per_sequence);
            }
        }
        assert!(model.forward_batch_with(&batch, false).is_err());
        assert!(
            model
                .forward_cached(&[1, 2], &mut model.new_mixer_states())
                .is_err()
        );

        model.set_depth_policy(DepthPolicy::Fixed(2)).unwrap();
        let (_, cache) = model.forward_batch(&batch).unwrap();
        assert_eq!(active_counts(&cache), [32, 32, 0]);
    }

    #[test]
    fn the_gate_gradient_matches_finite_differences() {
        // A larger gate scale, so the gate's share of the loss is measurable.
        let mut model = routed_with(MorConfig {
            alpha: 1.0,
            ..mor_config()
        });
        let ids = routed_ids();
        let batch = TokenBatch::new(&[&ids[..]]).unwrap();
        settle_thresholds(&mut model, &batch);
        // A fixed linear readout of the logits: its gradient is not shrunk by
        // the softmax, so small router gradients stand clear of f32 noise.
        let readout: Vec<f32> = (0..ids.len() * 24)
            .map(|i| ((i * 37 % 17) as f32 - 8.0) / 8.0)
            .collect();
        let run = |probe: &TransformerLm| {
            let (logits, cache) = probe.forward_batch_with(&batch, false).unwrap();
            let active: Vec<Vec<bool>> = cache.depth_active().iter().map(|a| a.to_vec()).collect();
            let loss: f64 = logits
                .data
                .iter()
                .zip(&readout)
                .map(|(&x, &w)| f64::from(x) * f64::from(w))
                .sum();
            (loss, cache, active)
        };
        let (_, cache, selected) = run(&model);
        assert_eq!(active_counts(&cache), [12, 6, 3]);
        model.zero_grad();
        let grad = Matrix::from_vec(ids.len(), 24, readout.clone());
        model.backward(&cache, &grad).unwrap();

        let epsilon = 1e-3;
        type Probe = fn(&mut TransformerLm) -> &mut Param;
        let probes: [(&str, Probe); 6] = [
            ("router 1", |m| &mut m.depth_routers[0].weight),
            ("router 2", |m| &mut m.depth_routers[1].weight),
            ("router 3", |m| &mut m.depth_routers[2].weight),
            ("looped norm", |m| &mut m.blocks[3].feed_forward_norm.weight),
            ("prelude attention output", |m| {
                &mut m.blocks[1].attention_mut().output.weight
            }),
            ("coda norm", |m| &mut m.blocks[5].attention_norm.weight),
        ];
        for (label, param) in probes {
            let analytic = param(&mut model).grad.data.clone();
            for (index, &analytic) in analytic.iter().enumerate().take(8) {
                let mut probe = model.clone();
                param(&mut probe).value.data[index] += epsilon;
                let (high, _, high_selected) = run(&probe);
                param(&mut probe).value.data[index] -= 2.0 * epsilon;
                let (low, _, low_selected) = run(&probe);
                // The selection is held fixed: a probe that moved it measures
                // a jump, not a gradient.
                assert_eq!((&high_selected, &low_selected), (&selected, &selected));
                let numeric = ((high - low) / (2.0 * f64::from(epsilon))) as f32;
                assert!(
                    (analytic - numeric).abs() < 2e-3 + 1e-2 * numeric.abs(),
                    "{label} {index}: {analytic} vs {numeric}"
                );
            }
            assert!(
                analytic[..8].iter().any(|&g| g.abs() > 2e-2),
                "{label} has no gradient {:?}",
                &analytic[..8]
            );
        }
    }

    fn memory_config(fuse_before: Vec<usize>) -> NgramMemoryConfig {
        NgramMemoryConfig {
            orders: vec![2, 3],
            heads: 2,
            rows: 200,
            width: 3,
            pad_id: 0,
            seed: 11,
            fuse_before,
        }
    }

    fn memory_rows(memory: &crate::ngram_memory::NgramMemory, batch: &TokenBatch) -> Matrix {
        let (mut rows, mut out) = (Vec::new(), Matrix::new(0, 0));
        memory.rows_for_batch(batch, &mut rows);
        memory.gather(&rows, &mut out);
        out
    }

    #[test]
    fn zero_tables_and_zero_value_bias_are_the_plain_model() {
        let batch = TokenBatch::new(&[&[3u32, 8, 1, 5, 2][..], &[7, 4, 9]]).unwrap();
        for (plain, memory) in [
            (
                looped(3),
                tiny().n_layers(4).moe_layers([]).looping(LoopConfig {
                    start: 1,
                    len: 2,
                    count: 3,
                }),
            ),
            (routed(), {
                use MixerKind::{Attention as A, GatedDelta as G};
                tiny()
                    .d_model(32)
                    .heads(4, 2, 8)
                    .n_layers(6)
                    .mixers([G, A, G, A, G, A])
                    .gated_delta(small_gated_delta())
                    .attention_window(Some(4))
                    .moe_layers([3])
                    .looping(LoopConfig {
                        start: 2,
                        len: 2,
                        count: 3,
                    })
                    .mor(mor_config())
            }),
        ] {
            let start = plain.config.looping.unwrap().start;
            let mut model = memory
                .ngram_memory(memory_config(vec![start - 1, start]))
                .build()
                .unwrap();
            assert_eq!(model.memory_fusions.len(), 2);
            // The fusions are drawn last: every other weight is the plain model's.
            assert_eq!(model.blocks, plain.blocks);
            assert_eq!(model.embedding, plain.embedding);
            assert_eq!(model.depth_routers, plain.depth_routers);
            let width = model.config.ngram_memory.as_ref().unwrap().token_width();
            assert_eq!(
                model.parameter_counts().total,
                plain.parameter_counts().total
                    + 2 * (2 * (width * model.config.d_model + model.config.d_model)
                        + 2 * model.config.d_model)
            );
            assert_eq!(model.parameter_counts(), model.config.parameter_counts());

            for fusion in &mut model.memory_fusions {
                fusion.value_bias.value.data.fill(0.0);
            }
            let zeros = Matrix::new(batch.rows(), width);
            let (expected, _) = plain.forward_batch(&batch).unwrap();
            let (actual, _) = model.forward_batch_memory(&batch, &zeros).unwrap();
            assert_eq!(actual, expected);

            // A model with memory refuses to run without it, and the reverse.
            assert!(model.forward_batch(&batch).is_err());
            assert!(plain.forward_batch_memory(&batch, &zeros).is_err());
            assert!(
                model
                    .forward_batch_memory(&batch, &Matrix::new(batch.rows(), width + 1))
                    .is_err()
            );
            assert!(
                model
                    .forward_cached(&[1], &mut model.new_mixer_states())
                    .is_err()
            );
            assert!(model.check_host_only("XLA").is_err());
        }
    }

    #[test]
    fn a_fusion_point_inside_the_loop_must_be_its_entry() {
        let build = |points| {
            tiny()
                .n_layers(4)
                .moe_layers([])
                .looping(LoopConfig {
                    start: 1,
                    len: 2,
                    count: 2,
                })
                .ngram_memory(memory_config(points))
                .build()
        };
        assert!(build(vec![1, 3]).is_ok());
        assert!(build(vec![2]).is_err());
        assert!(build(vec![3, 1]).is_err());
        assert!(build(vec![4]).is_err());
        let mut config = memory_config(vec![1]);
        config.pad_id = 24;
        assert!(tiny().ngram_memory(config).build().is_err());
    }

    #[test]
    fn the_memory_gradient_matches_finite_differences() {
        use crate::ngram_memory::NgramMemory;
        for routed in [false, true] {
            let ids = routed_ids();
            let batch = TokenBatch::new(&[&ids[..]]).unwrap();
            let mut model = if routed {
                use MixerKind::{Attention as A, GatedDelta as G};
                tiny()
                    .d_model(32)
                    .heads(4, 2, 8)
                    .n_layers(6)
                    .mixers([G, A, G, A, G, A])
                    .gated_delta(small_gated_delta())
                    .attention_window(Some(4))
                    .moe_layers([3])
                    .looping(LoopConfig {
                        start: 2,
                        len: 2,
                        count: 3,
                    })
                    .mor(MorConfig {
                        alpha: 1.0,
                        ..mor_config()
                    })
                    .ngram_memory(memory_config(vec![1, 2]))
                    .build()
                    .unwrap()
            } else {
                tiny()
                    .n_layers(4)
                    .moe_layers([])
                    .looping(LoopConfig {
                        start: 1,
                        len: 2,
                        count: 2,
                    })
                    .ngram_memory(memory_config(vec![0, 1]))
                    .build()
                    .unwrap()
            };
            let memory = NgramMemory::new(model.config.ngram_memory.clone().unwrap(), 24).unwrap();
            let read = memory_rows(&memory, &batch);
            if routed {
                let (_, cache) = model.forward_batch_memory(&batch, &read).unwrap();
                let quantiles: Vec<f32> = cache.depth[1..]
                    .iter()
                    .map(|pass| pass.quantile.unwrap())
                    .collect();
                model.set_depth_thresholds(&quantiles).unwrap();
            }
            let readout: Vec<f32> = (0..ids.len() * 24)
                .map(|i| ((i * 37 % 17) as f32 - 8.0) / 8.0)
                .collect();
            let run = |probe: &TransformerLm, read: &Matrix| {
                let (logits, cache) = probe
                    .forward_batch_inner(&batch, false, Some(read))
                    .unwrap();
                let active: Vec<Vec<bool>> =
                    cache.depth_active().iter().map(|a| a.to_vec()).collect();
                let loss: f64 = logits
                    .data
                    .iter()
                    .zip(&readout)
                    .map(|(&x, &w)| f64::from(x) * f64::from(w))
                    .sum();
                (loss, cache, active)
            };
            let (_, cache, selected) = run(&model, &read);
            model.zero_grad();
            let grad_memory = model
                .backward_memory(&cache, &Matrix::from_vec(ids.len(), 24, readout.clone()))
                .unwrap();
            assert_eq!((grad_memory.rows, grad_memory.cols), (read.rows, read.cols));
            assert!(model.backward(&cache, &Matrix::new(ids.len(), 24)).is_err());

            let epsilon = 1e-2;
            let check = |label: &str, analytic: f32, high: f64, low: f64| {
                let numeric = ((high - low) / (2.0 * f64::from(epsilon))) as f32;
                assert!(
                    (analytic - numeric).abs() < 2e-3 + 2e-2 * numeric.abs(),
                    "routed {routed} {label}: {analytic} vs {numeric}"
                );
            };
            // The memory rows themselves, at tokens that take every pass and
            // tokens that stop early.
            for index in (0..read.data.len()).step_by(7).take(24) {
                let mut probe = read.clone();
                probe.data[index] += epsilon;
                let (high, _, high_selected) = run(&model, &probe);
                probe.data[index] -= 2.0 * epsilon;
                let (low, _, low_selected) = run(&model, &probe);
                assert_eq!((&high_selected, &low_selected), (&selected, &selected));
                check(
                    &format!("memory {index}"),
                    grad_memory.data[index],
                    high,
                    low,
                );
            }
            assert!(grad_memory.data.iter().any(|&g| g.abs() > 1e-2));
            // And the fusion weights of both points.
            type Probe = fn(&mut TransformerLm) -> &mut Param;
            let probes: [(&str, Probe); 8] = [
                ("first key", |m| &mut m.memory_fusions[0].key.weight),
                ("first key bias", |m| &mut m.memory_fusions[0].key_bias),
                ("first value", |m| &mut m.memory_fusions[0].value.weight),
                ("first query norm", |m| {
                    &mut m.memory_fusions[0].query_norm.weight
                }),
                ("loop key norm", |m| {
                    &mut m.memory_fusions[1].key_norm.weight
                }),
                ("loop value bias", |m| &mut m.memory_fusions[1].value_bias),
                ("loop key", |m| &mut m.memory_fusions[1].key.weight),
                ("loop value", |m| &mut m.memory_fusions[1].value.weight),
            ];
            for (label, param) in probes {
                let analytic = param(&mut model).grad.data.clone();
                for (index, &analytic) in analytic.iter().enumerate().take(6) {
                    let mut probe = model.clone();
                    param(&mut probe).value.data[index] += epsilon;
                    let (high, _, high_selected) = run(&probe, &read);
                    param(&mut probe).value.data[index] -= 2.0 * epsilon;
                    let (low, _, low_selected) = run(&probe, &read);
                    assert_eq!((&high_selected, &low_selected), (&selected, &selected));
                    check(&format!("{label} {index}"), analytic, high, low);
                }
                assert!(
                    analytic[..6].iter().any(|&g| g.abs() > 1e-3),
                    "routed {routed} {label} has no gradient {:?}",
                    &analytic[..6]
                );
            }
        }
    }

    #[test]
    fn a_cached_decode_with_memory_reproduces_the_batch_forward() {
        use crate::ngram_memory::NgramMemory;
        let routed = {
            use MixerKind::{Attention as A, GatedDelta as G};
            tiny()
                .d_model(32)
                .heads(4, 2, 8)
                .n_layers(6)
                .mixers([G, A, G, A, G, A])
                .gated_delta(small_gated_delta())
                .attention_window(Some(4))
                .moe_layers([3])
                .looping(LoopConfig {
                    start: 2,
                    len: 2,
                    count: 3,
                })
                .mor(mor_config())
                .ngram_memory(memory_config(vec![1, 2]))
        };
        let plain = tiny()
            .n_layers(4)
            .moe_layers([])
            .looping(LoopConfig {
                start: 1,
                len: 2,
                count: 2,
            })
            .ngram_memory(memory_config(vec![0, 1]));
        for builder in [plain, routed] {
            let mut model = builder.build().unwrap();
            let memory = NgramMemory::new(model.config.ngram_memory.clone().unwrap(), 24).unwrap();
            let ids = routed_ids();
            let batch = TokenBatch::new(&[&ids[..]]).unwrap();
            if model.config.mor.is_some() {
                let (_, cache) = model
                    .forward_batch_memory(&batch, &memory_rows(&memory, &batch))
                    .unwrap();
                let quantiles: Vec<f32> = cache.depth[1..]
                    .iter()
                    .map(|pass| pass.quantile.unwrap())
                    .collect();
                model.set_depth_thresholds(&quantiles).unwrap();
            }
            let (expected, _) = model
                .forward_batch_inner(&batch, false, Some(&memory_rows(&memory, &batch)))
                .unwrap();

            // A prefill of three, then one token at a time with the earlier
            // tokens as the carry.
            let mut caches = model.new_mixer_states();
            let (mut rows, mut read) = (Vec::new(), Matrix::new(0, 0));
            let mut position = 0;
            for chunk in [3, 1, 1, 1, 1, 1, 1, 1, 1, 1] {
                let tokens = &ids[position..position + chunk];
                memory.rows_for(tokens, &ids[..position], &mut rows);
                memory.gather(&rows, &mut read);
                let logits = model
                    .forward_cached_memory(tokens, &mut caches, &read)
                    .unwrap();
                for row in 0..chunk {
                    for (actual, expected) in
                        logits.row(row).iter().zip(expected.row(position + row))
                    {
                        assert!(
                            (actual - expected).abs() < 1e-3,
                            "position {}: {actual} vs {expected}",
                            position + row
                        );
                    }
                }
                position += chunk;
            }
            assert_eq!(position, ids.len());
        }
    }

    use crate::ngram_memory::NgramMemory;

    /// Gated DeltaNet, window attention (window 4) and global MLA: with a
    /// MoE block, dense, and looped twice over its middle pair.
    fn carry_models() -> Vec<(&'static str, TransformerLm)> {
        use MixerKind::{Attention as A, GatedDelta as G, Mla as M};
        let base = || {
            tiny()
                .n_layers(4)
                .mixers([G, A, M, A])
                .gated_delta(small_gated_delta())
                .mla(MlaConfig::new(2, 4, 4, 8, 6))
                .attention_window(Some(4))
        };
        let looping = LoopConfig {
            start: 1,
            len: 2,
            count: 2,
        };
        vec![
            ("mixed", base().moe_layers([1]).build().unwrap()),
            ("dense", base().moe_layers([]).build().unwrap()),
            (
                "looped",
                base().moe_layers([1]).looping(looping).build().unwrap(),
            ),
        ]
    }

    const CARRY_STREAMS: [&[u32]; 2] = [
        &[3, 8, 1, 5, 2, 9, 4, 7, 11, 6, 2],
        &[9, 4, 4, 0, 11, 6, 2, 1, 7, 7, 3],
    ];

    /// FNV-1a over the bits of `values`.
    fn fingerprint(hash: &mut u64, values: &[f32]) {
        for value in values {
            for byte in value.to_bits().to_le_bytes() {
                *hash ^= u64::from(byte);
                *hash = hash.wrapping_mul(0x0100_0000_01b3);
            }
        }
    }

    /// The bits of the routed memory model's training step (logits, every
    /// gradient, the memory gradient), its two carried chunks and its cached
    /// decode.
    fn routed_fingerprint(mut model: TransformerLm, memory: &NgramMemory) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325;
        let batch = TokenBatch::new(&CARRY_STREAMS).unwrap();
        let read = memory_rows(memory, &batch);
        let (logits, cache) = model.forward_batch_memory(&batch, &read).unwrap();
        fingerprint(&mut hash, &logits.data);
        let readout: Vec<f32> = (0..logits.data.len())
            .map(|i| ((i * 37 % 17) as f32 - 8.0) / 8.0)
            .collect();
        model.zero_grad();
        let grad_memory = model
            .backward_memory(&cache, &Matrix::from_vec(logits.rows, logits.cols, readout))
            .unwrap();
        fingerprint(&mut hash, &grad_memory.data);
        for param in model.params_mut() {
            fingerprint(&mut hash, &param.grad.data);
        }
        let (first, second) = halves(6);
        let fresh = vec![model.new_mixer_states(); 2];
        let (a, _, carry) = model
            .forward_carried(
                &first,
                false,
                Some(&carried_rows(memory, &first, 0)),
                &fresh,
            )
            .unwrap();
        let (b, _, _) = model
            .forward_carried(
                &second,
                false,
                Some(&carried_rows(memory, &second, 6)),
                &carry,
            )
            .unwrap();
        fingerprint(&mut hash, &a.data);
        fingerprint(&mut hash, &b.data);
        let mut decoder = model.decoder_memory(memory);
        for &id in CARRY_STREAMS[0] {
            decoder.feed(&[id]).unwrap();
            fingerprint(&mut hash, decoder.logits().unwrap());
        }
        hash
    }

    /// `ExitedRows::Hidden` is bit for bit what tasks A3 to A7 built: the
    /// fingerprint is that of the same model, steps and decode at e7b5e4c.
    /// To regenerate: check out e7b5e4c in a worktree, copy
    /// `routed_fingerprint` there and print
    /// `{:#x}` of `routed_fingerprint(routed_memory())` on a host build.
    #[test]
    fn hidden_is_the_a3_model() {
        let (model, memory) = routed_memory();
        assert_eq!(
            model.config.mor.as_ref().unwrap().exited,
            ExitedRows::Hidden
        );
        assert_eq!(routed_fingerprint(model, &memory), 0x30f1_dbc6_3a0d_d465);
    }

    /// The routed model of the depth-routing tests with an n-gram memory,
    /// its thresholds set so each routed pass drops some tokens.
    fn routed_memory() -> (TransformerLm, NgramMemory) {
        routed_memory_with(ExitedRows::Hidden)
    }

    fn routed_memory_with(exited: ExitedRows) -> (TransformerLm, NgramMemory) {
        routed_memory_of(exited, false)
    }

    /// [`routed_memory_with`], with MLA as the first loop block when `mla`.
    fn routed_memory_of(exited: ExitedRows, mla: bool) -> (TransformerLm, NgramMemory) {
        use MixerKind::{Attention as A, GatedDelta as G, Mla as M};
        let builder = tiny()
            .d_model(32)
            .heads(4, 2, 8)
            .n_layers(6)
            .mixers([G, A, G, A, G, A]);
        let builder = if mla {
            builder
                .mixers([G, A, M, A, G, A])
                .mla(MlaConfig::new(2, 4, 4, 8, 6))
        } else {
            builder
        };
        let mut model = builder
            .gated_delta(small_gated_delta())
            .attention_window(Some(4))
            .moe_layers([3])
            .looping(LoopConfig {
                start: 2,
                len: 2,
                count: 3,
            })
            .mor(MorConfig {
                exited,
                ..mor_config()
            })
            .ngram_memory(memory_config(vec![1, 2]))
            .build()
            .unwrap();
        let memory = NgramMemory::new(model.config.ngram_memory.clone().unwrap(), 24).unwrap();
        let batch = TokenBatch::new(&CARRY_STREAMS).unwrap();
        let (_, cache) = model
            .forward_batch_memory(&batch, &memory_rows(&memory, &batch))
            .unwrap();
        let quantiles: Vec<f32> = cache.depth[1..]
            .iter()
            // A quantile is the gate of a token of the batch, so float noise
            // flips that token; the MLA model's thresholds sit just above it.
            .map(|pass| pass.quantile.unwrap() + if mla { 1e-4 } else { 0.0 })
            .collect();
        model.set_depth_thresholds(&quantiles).unwrap();
        (model, memory)
    }

    /// A routed model with an n-gram memory decodes on the device as on the
    /// host, token by token and in multi-token turns, and stops each token
    /// at the same depth; a batch of routed sequences matches single host
    /// decoders.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_routed_memory_model_decodes_on_the_device_as_on_the_host_or_skips_without_device() {
        match crate::cuda_training::cuda_doctor(0, 8192) {
            Ok(_) => {}
            Err(NetworkError::Cuda(message))
                if message.contains("NO_DEVICE") || message.contains("no CUDA-capable device") =>
            {
                crate::cuda_training::skip_without_cuda();
                return;
            }
            Err(error) => panic!("CUDA is present but the CUDA doctor failed: {error}"),
        }
        for exited in [ExitedRows::Hidden, ExitedRows::Visible] {
            for mla in [false, true] {
                routed_memory_decodes_on_the_device_as_on_the_host(exited, mla);
            }
        }
    }

    /// A Hidden pass that no token takes leaves its slot in each looped
    /// cache unwritten: with fresh device memory full of NaN, the decode
    /// still matches the host, as zeroed cache memory makes it.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_routed_decode_reads_no_unwritten_cache_slot_or_skips_without_device() {
        if crate::cuda_training::cuda_doctor(0, 8192).is_err() {
            return;
        }
        crate::gpu_model::POISON_UNINIT.set(true);
        for exited in [ExitedRows::Hidden, ExitedRows::Visible] {
            for mla in [false, true] {
                routed_memory_decodes_on_the_device_as_on_the_host(exited, mla);
            }
        }
        crate::gpu_model::POISON_UNINIT.set(false);
    }

    #[cfg(feature = "cuda")]
    fn routed_memory_decodes_on_the_device_as_on_the_host(exited: ExitedRows, mla: bool) {
        let (cpu, memory) = routed_memory_of(exited, mla);
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        let mut host = cpu.decoder_memory(&memory);
        let mut device = gpu.decoder_memory(&memory);
        // Not a prefix of the calibration streams: there the gates equal the
        // quantile thresholds and either side of a tie is right. 1e-2: 6.0's
        // plain FP32 device decode of this shape, no routing and no memory,
        // is already up to 4.5e-3 from the host.
        let turns: [&[u32]; 6] = [&[12, 8, 1, 5], &[7], &[2], &[9, 4, 11, 6, 0], &[6], &[13]];
        let ids: Vec<u32> = turns.concat();
        let batch = TokenBatch::new(&[&ids[..]]).unwrap();
        let (forward, _) = cpu
            .forward_batch_inner(&batch, false, Some(&memory_rows(&memory, &batch)))
            .unwrap();
        let looping = cpu.config.looping.unwrap();
        let (mut fed, mut writes) = (0, 0);
        for (turn, ids) in turns.iter().enumerate() {
            let (work, depths) = (
                crate::gpu_model::DECODE_WORK.get(),
                device.depth_counts().to_vec(),
            );
            host.feed(ids).unwrap();
            device.feed(ids).unwrap();
            fed += ids.len();
            let host_logits = host.logits.as_ref().unwrap();
            let host_last = host_logits.row(host_logits.rows - 1);
            let device_logits = device.logits.as_ref().unwrap();
            for (index, ((d, h), f)) in device_logits
                .data
                .iter()
                .zip(host_last)
                .zip(forward.row(fed - 1))
                .enumerate()
            {
                assert!(
                    (d - h).abs() <= 1e-2 && (d - f).abs() <= 1e-2,
                    "{exited:?} turn {turn}, logit {index}: {d} on the device vs {h} \
                     decoding and {f} in the batch forward on the host"
                );
            }
            // A single token runs whole blocks (1 each) outside the loop and
            // at the passes it takes; under Visible, mixer writes alone (1000
            // each) at the rest, and under Hidden nothing.
            if let [_] = ids {
                let depth = 1
                    + (0..looping.count)
                        .find(|&d| device.depth_counts()[d] > depths[d])
                        .unwrap();
                let skipped = match exited {
                    ExitedRows::Visible => 1_000 * looping.len * (looping.count - depth),
                    ExitedRows::Hidden => 0,
                };
                writes += skipped;
                let outside = cpu.config.schedule().len() - looping.len * looping.count;
                assert_eq!(
                    crate::gpu_model::DECODE_WORK.get() - work,
                    outside + looping.len * depth + skipped,
                    "{exited:?} turn {turn}, depth {depth}"
                );
            }
        }
        assert_eq!(device.depth_counts(), host.depth_counts());
        assert!(host.depth_counts()[0] > 0 && host.depth_counts()[2] > 0);
        assert_eq!(
            writes > 0,
            exited == ExitedRows::Visible,
            "a write-only pass ran"
        );

        // Thresholds from streams the batch turns do not start with, so no
        // gate sits on a threshold.
        let mor = MorConfig {
            exited,
            ..mor_config()
        };
        let mut cpu = if mla {
            routed_mla_builder(mor).build().unwrap()
        } else {
            routed_with(mor)
        };
        let calibration: [&[u32]; 2] = [
            &[12, 0, 13, 4, 9, 1, 3, 7, 2, 5, 11],
            &[10, 2, 6, 8, 0, 3, 13, 9, 4, 1, 6],
        ];
        settle_thresholds(&mut cpu, &TokenBatch::new(&calibration).unwrap());
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        assert_batch_matches_single(&cpu, &gpu, 1e-2);
    }

    /// Under `Visible` a chunk no token of which takes the last pass still
    /// writes its read-only rows into that pass's carried states, and the
    /// next chunk's active rows read them: two chunks give the logits of one
    /// sequence, on the host and on the device.
    #[test]
    fn an_empty_pass_writes_its_read_only_rows_into_the_carry() {
        let (mut model, memory) = routed_memory_with(ExitedRows::Visible);
        let full = TokenBatch::new(&CARRY_STREAMS).unwrap();
        let len = full.seq_len();
        let (_, cache) = model
            .forward_batch_inner(&full, false, Some(&carried_rows(&memory, &full, 0)))
            .unwrap();
        // The last pass's threshold between the first chunk's top gate and
        // the second chunk's, so only the second chunk takes it.
        let gates = &cache.depth.last().unwrap().gates;
        let top = |early: bool, cut: usize| {
            (0..2 * len)
                .filter(|row| (row % len < cut) == early)
                .map(|row| gates[row])
                .fold(0.0f32, f32::max)
        };
        let cut = [6, 5, 7, 4, 8]
            .into_iter()
            .find(|&cut| top(false, cut) > top(true, cut) + 1e-4)
            .expect("a cut whose second chunk has the higher gate");
        let mut thresholds = model.depth_thresholds().to_vec();
        *thresholds.last_mut().unwrap() = (top(true, cut) + top(false, cut)) / 2.0;
        model.set_depth_thresholds(&thresholds).unwrap();
        let (expected, _) = model
            .forward_batch_inner(&full, false, Some(&carried_rows(&memory, &full, 0)))
            .unwrap();
        let (first, second) = halves(cut);
        let chunks = |model: &TransformerLm| {
            let fresh = vec![model.new_mixer_states(); 2];
            let (a, a_cache, carry) = model
                .forward_carried(
                    &first,
                    false,
                    Some(&carried_rows(&memory, &first, 0)),
                    &fresh,
                )
                .unwrap();
            let (b, b_cache, _) = model
                .forward_carried(
                    &second,
                    false,
                    Some(&carried_rows(&memory, &second, cut)),
                    &carry,
                )
                .unwrap();
            (a, b, a_cache, b_cache)
        };
        let (a, b, a_cache, b_cache) = chunks(&model);
        let last = a_cache.depth.last().unwrap();
        assert!(!last.active.contains(&true) && last.read_only.contains(&true));
        assert!(b_cache.depth.last().unwrap().active.contains(&true));
        let rows = |a: &Matrix, b: &Matrix| -> Vec<f32> {
            (0..2)
                .flat_map(|stream| {
                    (0..len).flat_map(move |position| {
                        if position < cut {
                            a.row(stream * cut + position).to_vec()
                        } else {
                            b.row(stream * (len - cut) + position - cut).to_vec()
                        }
                    })
                })
                .collect()
        };
        let host = rows(&a, &b);
        for (x, y) in host.iter().zip(&expected.data) {
            assert!((x - y).abs() < 1e-5, "{x} vs {y}");
        }
        #[cfg(feature = "cuda")]
        if crate::cuda_training::cuda_doctor(0, 8192).is_ok() {
            let mut device = model.clone();
            device.set_mixed_precision(false);
            device.to_cuda(0, 8192).unwrap();
            let (a, b, _, _) = chunks(&device);
            // FP32 on the device sits within 1e-6 of the host here, and the
            // missing write moves a logit by about 2e-3: a tight bound.
            for (x, y) in rows(&a, &b).iter().zip(&host) {
                assert!((x - y).abs() < 1e-4, "device chunks: {x} vs {y}");
            }
        }
    }

    /// Both streams cut at `cut`: the first parts and the second parts.
    fn halves(cut: usize) -> (TokenBatch, TokenBatch) {
        let first: Vec<&[u32]> = CARRY_STREAMS.iter().map(|s| &s[..cut]).collect();
        let second: Vec<&[u32]> = CARRY_STREAMS.iter().map(|s| &s[cut..]).collect();
        (
            TokenBatch::new(&first).unwrap(),
            TokenBatch::new(&second).unwrap(),
        )
    }

    /// The memory rows of `batch`, a chunk starting at position `before`.
    fn carried_rows(memory: &NgramMemory, batch: &TokenBatch, before: usize) -> Matrix {
        let carry: Vec<&[u32]> = CARRY_STREAMS.iter().map(|s| &s[..before]).collect();
        let (mut rows, mut out) = (Vec::new(), Matrix::new(0, 0));
        memory.rows_for_batch_carried(batch, &carry, &mut rows);
        memory.gather(&rows, &mut out);
        out
    }

    #[test]
    fn two_chunks_with_carry_give_the_logits_of_one_sequence() {
        let full = TokenBatch::new(&CARRY_STREAMS).unwrap();
        let len = full.seq_len();
        let mut cases: Vec<(&str, TransformerLm, Option<NgramMemory>)> = carry_models()
            .into_iter()
            .map(|(label, model)| (label, model, None))
            .collect();
        let (routed, memory) = routed_memory();
        cases.push(("routed with memory", routed, Some(memory)));
        let (routed, memory) = routed_memory_with(ExitedRows::Visible);
        cases.push(("visible routed with memory", routed, Some(memory)));
        let (routed, memory) = routed_memory_of(ExitedRows::Hidden, true);
        cases.push(("routed MLA with memory", routed, Some(memory)));
        let (routed, memory) = routed_memory_of(ExitedRows::Visible, true);
        cases.push(("visible routed MLA with memory", routed, Some(memory)));
        for (label, model, memory) in &cases {
            let read = |batch: &TokenBatch, before: usize| {
                memory.as_ref().map(|m| carried_rows(m, batch, before))
            };
            let (expected, _) = model
                .forward_batch_inner(&full, false, read(&full, 0).as_ref())
                .unwrap();
            // Inside the first window, and past a Gated DeltaNet chunk.
            for cut in [3, 6] {
                let (first, second) = halves(cut);
                let fresh = vec![model.new_mixer_states(); 2];
                let (a, _, carry) = model
                    .forward_carried(&first, false, read(&first, 0).as_ref(), &fresh)
                    .unwrap();
                let (b, _, after) = model
                    .forward_carried(&second, false, read(&second, cut).as_ref(), &carry)
                    .unwrap();
                for stream in 0..2 {
                    for position in 0..len {
                        let actual = if position < cut {
                            a.row(stream * cut + position)
                        } else {
                            b.row(stream * (len - cut) + position - cut)
                        };
                        for (x, y) in actual.iter().zip(expected.row(stream * len + position)) {
                            assert!(
                                (x - y).abs() < 1e-5,
                                "{label} cut {cut} stream {stream} position {position}: {x} vs {y}"
                            );
                        }
                    }
                }
                assert!(
                    after.iter().flatten().all(|state| state.len() == len),
                    "{label}"
                );
            }
        }
    }

    /// A padded chunk ends its stream: under both forms its padding rows
    /// take positions in the carried MLA caches that no query reads, and
    /// its other rows match one unpadded sequence.
    #[test]
    fn a_padded_carried_chunk_of_routed_mla_masks_its_padding() {
        let full = TokenBatch::new(&CARRY_STREAMS).unwrap();
        let len = full.seq_len();
        let (first, _) = halves(6);
        let short = 9;
        let second =
            TokenBatch::new(&[&CARRY_STREAMS[0][6..], &CARRY_STREAMS[1][6..short]]).unwrap();
        for exited in [ExitedRows::Hidden, ExitedRows::Visible] {
            let (model, memory) = routed_memory_of(exited, true);
            let read = |batch: &TokenBatch, before: usize| carried_rows(&memory, batch, before);
            let (expected, _) = model
                .forward_batch_inner(&full, false, Some(&read(&full, 0)))
                .unwrap();
            let fresh = vec![model.new_mixer_states(); 2];
            let (_, _, carry) = model
                .forward_carried(&first, false, Some(&read(&first, 0)), &fresh)
                .unwrap();
            let (b, _, after) = model
                .forward_carried(&second, false, Some(&read(&second, 6)), &carry)
                .unwrap();
            for stream in 0..2 {
                let end = if stream == 0 { len } else { short };
                for position in 6..end {
                    let actual = b.row(stream * (len - 6) + position - 6);
                    for (x, y) in actual.iter().zip(expected.row(stream * len + position)) {
                        assert!(
                            (x - y).abs() < 1e-5,
                            "{exited:?} stream {stream} position {position}: {x} vs {y}"
                        );
                    }
                }
            }
            // The MLA block's state at each of the three passes.
            for state in [2, 4, 6] {
                let MixerState::Mla(cache) = &after[1][state] else {
                    panic!("state {state} is not MLA");
                };
                assert_eq!(cache.len(), len);
                assert!(
                    cache.valid()[short..].iter().all(|&valid| !valid),
                    "{exited:?} state {state}"
                );
            }
        }
    }

    #[test]
    fn no_gradient_reaches_the_carried_state() {
        let (_, mut model) = carry_models().remove(1);
        let (first, second) = halves(6);
        let fresh = vec![model.new_mixer_states(); 2];
        let (_, carry) = model.evaluate_carried(&first, &fresh, None).unwrap();
        let before = format!("{carry:?}");
        model.zero_grad();
        model
            .accumulate_step_carried(&second, &carry, None)
            .unwrap();
        assert_eq!(format!("{carry:?}"), before, "the carry is left as it was");

        // With the carry held fixed, the chunk's loss depends on the weights
        // through this chunk alone: that is the gradient wanted.
        let fixed = |probe: &TransformerLm| {
            probe
                .evaluate_carried(&second, &carry, None)
                .unwrap()
                .0
                .lm_loss
        };
        // Recomputing the carry from the probed weights adds the path through
        // the first chunk, which the gradient must not have.
        let through = |probe: &TransformerLm| {
            let (_, carry) = probe.evaluate_carried(&first, &fresh, None).unwrap();
            probe
                .evaluate_carried(&second, &carry, None)
                .unwrap()
                .0
                .lm_loss
        };
        let epsilon = 1e-2;
        type Probe = fn(&mut TransformerLm) -> &mut Param;
        // The MLA cache holds latents, which `W_UK` expands anew each chunk:
        // its gradient comes from the history with the current weights, and
        // the carry barely depends on it, so only the held check applies.
        let probes: [(&str, Probe); 4] = [
            ("gated delta query", |m| match &mut m.blocks[0].mixer {
                Mixer::GatedDelta(layer) => &mut layer.query.weight,
                _ => unreachable!(),
            }),
            ("window attention key", |m| {
                &mut m.blocks[1].attention_mut().key.weight
            }),
            ("mla latent down", |m| match &mut m.blocks[2].mixer {
                Mixer::Mla(layer) => &mut layer.down.weight,
                _ => unreachable!(),
            }),
            ("mla key up", |m| match &mut m.blocks[2].mixer {
                Mixer::Mla(layer) => &mut layer.key_up.weight,
                _ => unreachable!(),
            }),
        ];
        for (label, param) in probes {
            let analytic = param(&mut model).grad.data.clone();
            let mut differs = false;
            for (index, &analytic) in analytic.iter().enumerate().take(8) {
                let numeric = |loss: &dyn Fn(&TransformerLm) -> f32| {
                    let mut probe = model.clone();
                    param(&mut probe).value.data[index] += epsilon;
                    let high = loss(&probe);
                    param(&mut probe).value.data[index] -= 2.0 * epsilon;
                    (high - loss(&probe)) / (2.0 * epsilon)
                };
                let (held, full) = (numeric(&fixed), numeric(&through));
                assert!(
                    (analytic - held).abs() < 1e-2,
                    "{label} {index}: {analytic} vs {held}"
                );
                differs |= (full - held).abs() > 1e-3;
            }
            assert!(
                analytic[..8].iter().any(|g| g.abs() > 1e-3),
                "{label} has no gradient"
            );
            assert!(
                differs || label == "mla key up",
                "{label}: the first chunk does not depend on it"
            );
        }
    }

    #[test]
    fn a_parked_state_resumes_bit_equal() {
        let (routed, memory) = routed_memory();
        let (_, looped) = carry_models().remove(2);
        let bits = |m: &Matrix| m.data.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (label, model, memory) in [
            ("routed with memory", &routed, Some(&memory)),
            ("looped", &looped, None),
        ] {
            let read =
                |batch: &TokenBatch, before: usize| memory.map(|m| carried_rows(m, batch, before));
            let (first, second) = halves(6);
            let fresh = vec![model.new_mixer_states(); 2];
            let (_, _, carry) = model
                .forward_batch_carried(&first, &fresh, read(&first, 0).as_ref())
                .unwrap();
            let (direct, _, direct_after) = model
                .forward_batch_carried(&second, &carry, read(&second, 6).as_ref())
                .unwrap();

            // Park each stream in its own host buffer and drop the original;
            // other streams run in between.
            let parked: Vec<Vec<MixerState>> = carry.to_vec();
            drop(carry);
            model
                .forward_batch_carried(&second, &fresh, read(&second, 0).as_ref())
                .unwrap();
            let (resumed, _, resumed_after) = model
                .forward_batch_carried(&second, &parked, read(&second, 6).as_ref())
                .unwrap();
            assert_eq!(bits(&direct), bits(&resumed), "{label}");
            assert_eq!(
                format!("{direct_after:?}"),
                format!("{resumed_after:?}"),
                "{label}"
            );
        }
    }

    /// A mixer state's numbers, for comparing a device's against the host's.
    #[cfg(feature = "cuda")]
    fn state_values(state: &MixerState) -> (usize, Vec<f32>) {
        let values = match state {
            MixerState::Attention(cache) => {
                let positions = cache.positions().iter().map(|&at| at as f32);
                [cache.keys(), cache.values()]
                    .concat()
                    .into_iter()
                    .chain(positions)
                    .collect()
            }
            MixerState::Mla(cache) => {
                let valid = cache
                    .valid()
                    .iter()
                    .map(|&valid| f32::from(u8::from(valid)));
                [cache.latents(), cache.rope_keys()]
                    .concat()
                    .into_iter()
                    .chain(valid)
                    .collect()
            }
            MixerState::GatedDelta(state) => state
                .heads
                .iter()
                .chain(std::iter::once(&state.conv_tail))
                .flat_map(|matrix| matrix.data.clone())
                .collect(),
        };
        (state.len(), values)
    }

    #[cfg(feature = "cuda")]
    fn assert_close_values(label: &str, device: &[f32], host: &[f32]) {
        assert_eq!(device.len(), host.len(), "{label}");
        for (x, y) in device.iter().zip(host) {
            assert!((x - y).abs() < 2e-3, "{label}: {x} vs {y}");
        }
    }

    /// Carried chunks on the device: the logits, the states after each chunk
    /// and one training step from a carried state equal the host's, for the
    /// dense, routed and looped models.
    #[cfg(feature = "cuda")]
    #[test]
    fn device_carried_chunks_equal_host_or_skip_without_device() {
        if crate::cuda_training::cuda_doctor(0, 8192).is_err() {
            return;
        }
        let (first, second) = halves(6);
        for (label, mut host) in carry_models() {
            host.set_mixed_precision(false);
            let mut device = host.clone();
            device.to_cuda(0, 8192).unwrap();
            let fresh = vec![host.new_mixer_states(); 2];
            let chunks = |model: &TransformerLm| {
                let (a, _, carry) = model.forward_batch_carried(&first, &fresh, None).unwrap();
                let (b, _, after) = model.forward_batch_carried(&second, &carry, None).unwrap();
                (a, b, carry, after)
            };
            let (device_a, device_b, _, device_after) = chunks(&device);
            let (host_a, host_b, carry, host_after) = chunks(&host);
            assert_close_values(&format!("{label} first"), &device_a.data, &host_a.data);
            assert_close_values(&format!("{label} second"), &device_b.data, &host_b.data);
            for (device, host) in device_after
                .iter()
                .flatten()
                .zip(host_after.iter().flatten())
            {
                let ((device_len, device), (host_len, host)) =
                    (state_values(device), state_values(host));
                assert_eq!(device_len, host_len, "{label}");
                assert_close_values(&format!("{label} state"), &device, &host);
            }

            let mut losses = Vec::new();
            for model in [&mut device, &mut host] {
                model.zero_grad();
                let (loss, ..) = model
                    .accumulate_step_carried(&second, &carry, None)
                    .unwrap();
                model.step(1.0);
                losses.push(loss.lm_loss);
            }
            assert!((losses[0] - losses[1]).abs() < 2e-3, "{label} loss");
            device.to_cpu().unwrap();
            let (device_a, device_b, ..) = chunks(&device);
            let (host_a, host_b, ..) = chunks(&host);
            assert_close_values(&format!("{label} trained"), &device_a.data, &host_a.data);
            assert_close_values(&format!("{label} trained"), &device_b.data, &host_b.data);
        }
    }

    /// Depth routing with an n-gram memory carries on the device too: the
    /// chunk logits and states, then every parameter gradient and dL/dmemory
    /// of one carried step equal the host's. Under BF16 the carried step
    /// stays finite and tracks the host loss.
    #[cfg(feature = "cuda")]
    #[test]
    fn device_carried_routed_memory_equals_host_or_skip_without_device() {
        if crate::cuda_training::cuda_doctor(0, 8192).is_err() {
            return;
        }
        for exited in [ExitedRows::Hidden, ExitedRows::Visible] {
            for mla in [false, true] {
                device_carried_routed_memory_equals_host(exited, mla, false);
            }
            // A padded second chunk: its padding joins the MLA caches masked,
            // and its second stream has fewer valid rows (2) than the conv
            // tail (3), so that tail joins the old one with the new rows.
            device_carried_routed_memory_equals_host(exited, true, true);
        }
    }

    #[cfg(feature = "cuda")]
    fn device_carried_routed_memory_equals_host(exited: ExitedRows, mla: bool, padded: bool) {
        let (first, mut second) = halves(6);
        if padded {
            second = TokenBatch::new(&[&CARRY_STREAMS[0][6..], &CARRY_STREAMS[1][6..8]]).unwrap();
        }
        let (mut host, memory) = routed_memory_of(exited, mla);
        host.set_mixed_precision(false);
        let (rows_first, rows_second) = (
            carried_rows(&memory, &first, 0),
            carried_rows(&memory, &second, 6),
        );
        let mut device = host.clone();
        device.to_cuda(0, 8192).unwrap();
        let fresh = vec![host.new_mixer_states(); 2];
        let chunks = |model: &TransformerLm| {
            let (a, _, carry) = model
                .forward_batch_carried(&first, &fresh, Some(&rows_first))
                .unwrap();
            let (b, _, after) = model
                .forward_batch_carried(&second, &carry, Some(&rows_second))
                .unwrap();
            (a, b, carry, after)
        };
        let (device_a, device_b, _, device_after) = chunks(&device);
        let (host_a, host_b, carry, host_after) = chunks(&host);
        assert_close_values("first", &device_a.data, &host_a.data);
        assert_close_values("second", &device_b.data, &host_b.data);
        for (device, host) in device_after
            .iter()
            .flatten()
            .zip(host_after.iter().flatten())
        {
            let ((device_len, device), (host_len, host)) =
                (state_values(device), state_values(host));
            assert_eq!(device_len, host_len);
            assert_close_values("state", &device, &host);
        }

        let mut steps = Vec::new();
        for model in [&mut device, &mut host] {
            model.zero_grad();
            let (loss, grad_memory, _) = model
                .accumulate_step_carried(&second, &carry, Some(&rows_second))
                .unwrap();
            steps.push((loss.lm_loss, grad_memory));
        }
        assert!((steps[0].0 - steps[1].0).abs() < 2e-3, "carried loss");
        assert_close_values("dL/dmemory", &steps[0].1.data, &steps[1].1.data);
        device.to_cpu().unwrap();
        for (index, (device, host)) in device
            .params_mut()
            .into_iter()
            .zip(host.params_mut())
            .enumerate()
        {
            assert_close_values(&format!("grad {index}"), &device.grad.data, &host.grad.data);
        }

        let mut narrow = host.clone();
        narrow.set_mixed_precision(true);
        narrow.to_cuda(0, 8192).unwrap();
        narrow.zero_grad();
        let (loss, grad_memory, after) = narrow
            .accumulate_step_carried(&second, &carry, Some(&rows_second))
            .unwrap();
        assert!(loss.lm_loss.is_finite() && grad_memory.data.iter().all(|v| v.is_finite()));
        assert!(
            after
                .iter()
                .flatten()
                .all(|state| state.len() == CARRY_STREAMS[0].len())
        );
        let relative = (loss.lm_loss - steps[1].0).abs() / steps[1].0;
        assert!(
            relative < 0.02,
            "BF16 carried loss {} vs {}",
            loss.lm_loss,
            steps[1].0
        );
    }

    /// A device step of a memory model refuses a missing memory and one
    /// with the wrong row count, as the host step does.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_device_step_refuses_a_memory_model_without_its_memory_or_skips_without_device() {
        if crate::cuda_training::cuda_doctor(0, 8192).is_err() {
            return;
        }
        let (mut model, memory) = routed_memory();
        model.to_cuda(0, 8192).unwrap();
        let batch = TokenBatch::new(&CARRY_STREAMS).unwrap();
        assert!(model.accumulate_step(&batch).is_err(), "no memory");
        let (first, _) = halves(6);
        let short = memory_rows(&memory, &first);
        assert!(
            model.accumulate_step_memory(&batch, &short).is_err(),
            "wrong rows"
        );
    }

    // ---- Kaze-T v0.3 task A8: persistence and checkpoint validation ----

    /// Attention only, so every export and `quantize` get past their mixer
    /// check: a window, a loop with a MoE block in it, depth routing and an
    /// n-gram memory.
    fn attention_routed_memory(mor: MorConfig) -> TransformerLm {
        tiny()
            .d_model(32)
            .heads(4, 2, 8)
            .n_layers(6)
            .attention_window(Some(4))
            .moe_layers([3])
            .looping(LoopConfig {
                start: 2,
                len: 2,
                count: 3,
            })
            .mor(mor)
            .ngram_memory(memory_config(vec![1, 2]))
            .build()
            .unwrap()
    }

    fn a8_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("rb_a8_{}_{name}", std::process::id()))
    }

    /// `model`'s logits on two streams through its n-gram memory.
    fn memory_logits(model: &TransformerLm, memory: &crate::ngram_memory::NgramMemory) -> Matrix {
        let batch = TokenBatch::new(&CARRY_STREAMS).unwrap();
        model
            .forward_batch_memory(&batch, &memory_rows(memory, &batch))
            .unwrap()
            .0
    }

    #[test]
    fn a_6_0_checkpoint_loads_unchanged() {
        // Written at the 6.0 merge 5e4e48b: Gated DeltaNet, attention and MLA
        // mixers, MoE in layers 1 and 3, an untied head and an MTP head,
        // after one Adam step. The logits are what 6.0 computed.
        let fixture = |name: &str| format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
        let bytes = std::fs::read(fixture("tiny_6_0.logits")).unwrap();
        let want: Vec<f32> = bytes
            .chunks(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        let from_bin = TransformerLm::load_bin(fixture("tiny_6_0.rbw")).unwrap();
        let from_json = TransformerLm::load_json(fixture("tiny_6_0.json")).unwrap();
        assert_eq!(from_bin.config, from_json.config);
        assert_eq!(from_bin.config.moe_passes, 1);
        assert!(from_bin.config.mor.is_none() && from_bin.config.ngram_memory.is_none());
        for model in [from_bin, from_json] {
            let (logits, _) = model.forward_train(&[&[3u32, 8, 1, 5, 2, 9][..]]).unwrap();
            assert_eq!(logits.data.len(), want.len());
            for (got, want) in logits.data.iter().zip(&want) {
                assert_eq!(got.to_bits(), want.to_bits(), "{got} vs {want}");
            }
        }
    }

    #[test]
    fn load_json_fits_a_small_thread_stack() {
        // A `DeviceParam` held inline made every `Param` about 1 KB under
        // `cuda`, and the derived `TransformerBlock` visitor needed 4 to 8
        // MiB of stack in a debug build: `load_json` aborted on a spawned
        // thread's default 2 MiB.
        let path = format!(
            "{}/tests/fixtures/tiny_6_0.json",
            env!("CARGO_MANIFEST_DIR")
        );
        std::thread::Builder::new()
            .stack_size(1 << 20)
            .spawn(move || TransformerLm::load_json(path).map(|_| ()))
            .unwrap()
            .join()
            .unwrap()
            .unwrap();
    }

    #[test]
    fn a_routed_memory_model_round_trips_through_json_and_bin() {
        for mla in [false, true] {
            let mor = MorConfig {
                exited: ExitedRows::Visible,
                gate: GateForm::AboveThreshold,
                ..mor_config()
            };
            let builder = if mla {
                routed_mla_builder(mor)
            } else {
                routed_builder(mor)
            };
            let mut model = builder
                .ngram_memory(memory_config(vec![1, 2]))
                .optimizer(Optimizer::adam(1e-2))
                .build()
                .unwrap();
            let memory = NgramMemory::new(model.config.ngram_memory.clone().unwrap(), 24).unwrap();
            model.set_depth_thresholds(&[0.031, 0.047]).unwrap();
            model.depth_updates = 7;
            let want = memory_logits(&model, &memory);
            let json = a8_path(&format!("routed_{mla}.json"));
            let bin = a8_path(&format!("routed_{mla}.rbw"));
            model.save_json(&json).unwrap();
            model.save_bin(&bin, Precision::F32).unwrap();
            let loaded = [
                TransformerLm::load_json(&json).unwrap(),
                TransformerLm::load_bin(&bin).unwrap(),
            ];
            std::fs::remove_file(&json).ok();
            std::fs::remove_file(&bin).ok();
            for loaded in loaded {
                assert_eq!(loaded, model);
                assert_eq!(loaded.depth_updates, 7);
                assert_eq!(loaded.depth_thresholds, [0.031, 0.047]);
                let mor = loaded.config.mor.as_ref().unwrap();
                assert_eq!(
                    (mor.exited, mor.gate),
                    (ExitedRows::Visible, GateForm::AboveThreshold)
                );
                assert_eq!(loaded.config.attention_window, Some(4));
                let FeedForward::Moe(moe) = &loaded.blocks[3].feed_forward else {
                    panic!("block 3 is MoE");
                };
                assert_eq!(moe.router.passes(), 3);
                assert_eq!(loaded.memory_fusions.len(), 2);
                assert_eq!(memory_logits(&loaded, &memory).data, want.data);
            }
        }
        // A 6.1 checkpoint from before ExitedRows and GateForm.
        let mut value = serde_json::to_value(routed()).unwrap();
        let mor = value["config"]["mor"].as_object_mut().unwrap();
        mor.remove("exited").unwrap();
        mor.remove("gate").unwrap();
        let config: TransformerConfig = serde_json::from_value(value["config"].clone()).unwrap();
        let mor = config.mor.unwrap();
        assert_eq!(
            (mor.exited, mor.gate),
            (ExitedRows::Visible, GateForm::Plain)
        );
    }

    /// Saves `model` as JSON, applies `edit` and loads it back.
    fn crafted_json(
        model: &TransformerLm,
        name: &str,
        edit: impl FnOnce(&mut serde_json::Value),
    ) -> Result<TransformerLm, NetworkError> {
        let mut value = serde_json::to_value(model).unwrap();
        edit(&mut value);
        let path = a8_path(name);
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let result = TransformerLm::load_json(&path);
        std::fs::remove_file(&path).ok();
        result
    }

    #[test]
    fn a_crafted_memory_width_or_short_weight_is_refused_without_a_panic() {
        let model = attention_routed_memory(mor_config());
        // tables * width overflows a usize: token_width and the fusion
        // parameter count must not multiply it unchecked.
        let result = crafted_json(&model, "width.json", |v| {
            v["config"]["ngram_memory"]["width"] = serde_json::json!(usize::MAX / 2 + 1);
        });
        assert!(
            matches!(result, Err(NetworkError::InvalidConfig(_))),
            "{result:?}"
        );
        // A weight with its shape intact and one value missing would pass the
        // layout check and be indexed past its end by the forward pass.
        let result = crafted_json(&model, "short.json", |v| {
            v["embedding"]["weight"]["data"]
                .as_array_mut()
                .unwrap()
                .pop();
        });
        assert!(result.is_err(), "{result:?}");
        // A few bytes asking for a 10^18-value weight.
        let result = crafted_json(&model, "huge.json", |v| {
            v["final_norm"]["weight"] =
                serde_json::json!({"rows": 1_000_000_000u64, "cols": 1_000_000_000u64, "data": []});
        });
        assert!(result.is_err(), "{result:?}");
    }

    #[test]
    fn a_crafted_json_snapshot_is_refused_without_a_panic() {
        let model = attention_routed_memory(mor_config());
        assert!(crafted_json(&model, "same.json", |_| {}).is_ok());
        type Edit = Box<dyn FnOnce(&mut serde_json::Value)>;
        let cases: [(&str, Edit); 6] = [
            (
                "a block short",
                Box::new(|v| {
                    v["blocks"].as_array_mut().unwrap().pop();
                }),
            ),
            (
                "a block over",
                Box::new(|v| {
                    let block = v["blocks"][0].clone();
                    v["blocks"].as_array_mut().unwrap().push(block);
                }),
            ),
            (
                "a router pass short",
                Box::new(|v| {
                    v["blocks"][3]["feed_forward"]["Moe"]["router"]["later_passes"]
                        .as_array_mut()
                        .unwrap()
                        .pop();
                }),
            ),
            (
                "a dense block where MoE is",
                Box::new(|v| {
                    v["blocks"][3] = v["blocks"][2].clone();
                }),
            ),
            (
                "a fusion of the wrong width",
                Box::new(|v| {
                    v["memory_fusions"][0]["key"]["weight"] =
                        serde_json::json!({"rows": 32, "cols": 1, "data": vec![0.0; 32]});
                }),
            ),
            (
                "a loop past the model",
                Box::new(|v| {
                    v["config"]["looping"]["start"] = serde_json::json!(usize::MAX);
                }),
            ),
        ];
        for (name, edit) in cases {
            let result = crafted_json(&model, "crafted.json", edit);
            assert!(result.is_err(), "{name} must be refused");
        }
        // The XLA-only extras must match the shapes the features name.
        let features = LmFeatures {
            qk_norm: true,
            ngram: Some(NgramConfig {
                orders: vec![2],
                buckets: 5,
            }),
            ..LmFeatures::default()
        };
        let model = tiny().features(features).build().unwrap();
        assert!(crafted_json(&model, "extras.json", |_| {}).is_ok());
        let result = crafted_json(&model, "extras.json", |v| {
            v["extras"].as_array_mut().unwrap().pop();
        });
        assert!(
            matches!(result, Err(NetworkError::InvalidSnapshot(_))),
            "{result:?}"
        );
        let result = crafted_json(&model, "extras.json", |v| {
            let last = v["extras"].as_array().unwrap().len() - 1;
            v["extras"][last] = serde_json::json!({"rows": 4, "cols": 16, "data": vec![0.0; 64]});
        });
        assert!(
            matches!(result, Err(NetworkError::InvalidSnapshot(_))),
            "{result:?}"
        );
    }

    #[test]
    fn loop_and_ngram_limits_are_checked_without_overflow() {
        let looped = |looping| tiny().moe_layers([]).looping(looping).build();
        assert!(
            looped(LoopConfig {
                start: 1,
                len: 1,
                count: 3
            })
            .is_ok()
        );
        for looping in [
            LoopConfig {
                start: usize::MAX,
                len: 2,
                count: 2,
            },
            LoopConfig {
                start: 2,
                len: usize::MAX,
                count: 2,
            },
            LoopConfig {
                start: 1,
                len: 1,
                count: MAX_LOOP_COUNT + 1,
            },
            LoopConfig {
                start: 1,
                len: 1,
                count: usize::MAX,
            },
        ] {
            assert!(looped(looping).is_err(), "{looping:?}");
        }
        let mut model = looped(LoopConfig {
            start: 1,
            len: 1,
            count: 3,
        })
        .unwrap();
        assert!(model.set_loop_count(MAX_LOOP_COUNT).is_ok());
        assert!(model.set_loop_count(MAX_LOOP_COUNT + 1).is_err());
        let mut config = model.config.clone();
        config.moe_passes = MAX_LOOP_COUNT + 1;
        assert!(config.validate().is_err());

        let ngram = |orders: Vec<usize>, buckets| {
            tiny()
                .features(LmFeatures {
                    ngram: Some(NgramConfig { orders, buckets }),
                    ..LmFeatures::default()
                })
                .build()
        };
        assert!(ngram(vec![2, 3], 7).is_ok());
        assert!(ngram(vec![2, 3], MAX_NGRAM_BUCKETS + 1).is_err());
        assert!(ngram(vec![2; MAX_NGRAM_ORDERS + 1], 7).is_err());
    }

    #[test]
    fn weights_needed_counts_every_6_1_part() {
        // Everything but the untied head and the final norm is counted.
        let features = LmFeatures {
            qk_norm: true,
            attention_gate: Some(AttentionGate::Element),
            value_residual: true,
            logit_softcap: None,
            ngram: Some(NgramConfig {
                orders: vec![2, 3],
                buckets: 11,
            }),
        };
        let mut configs = vec![
            tiny().build().unwrap().config,
            tiny().features(features).build().unwrap().config,
            routed().config,
            attention_routed_memory(mor_config()).config,
        ];
        let mut huge = configs[3].clone();
        huge.moe_passes = 7;
        configs.push(huge);
        for config in configs {
            let total = config.parameter_counts().total as u128;
            let needed = weights_needed(&config);
            let slack = ((config.vocab_size + 1) * config.d_model) as u128;
            assert!(
                needed <= total && total - needed <= slack,
                "{needed} of {total}"
            );
        }
    }

    #[test]
    fn a_bin_header_with_huge_6_1_parts_is_refused() {
        let model = attention_routed_memory(mor_config());
        let path = a8_path("huge.rbw");
        let mut saved = model.clone();
        saved.save_bin(&path, Precision::F32).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let length = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        let original: serde_json::Value = serde_json::from_slice(&bytes[16..16 + length]).unwrap();
        type Edit = fn(&mut serde_json::Value);
        let edits: [(&str, Edit); 3] = [
            ("fusion width", |h| {
                h["config"]["ngram_memory"]["width"] = serde_json::json!(4096)
            }),
            ("router passes", |h| {
                h["config"]["moe_passes"] = serde_json::json!(MAX_LOOP_COUNT + 1)
            }),
            ("depth routers", |h| {
                h["config"]["mor"]["shares"] = serde_json::json!(vec![0.5; 4000]);
            }),
        ];
        for (name, edit) in edits {
            let mut header = original.clone();
            edit(&mut header);
            let header = serde_json::to_vec(&header).unwrap();
            let mut crafted = bytes[..8].to_vec();
            crafted.extend((header.len() as u64).to_le_bytes());
            crafted.extend(&header);
            crafted.extend(&bytes[16 + length..]);
            std::fs::write(&path, crafted).unwrap();
            // The caps refuse the passes and the routers before anything is
            // sized; a fusion width at its cap only the file length can.
            let error = TransformerLm::load_bin(&path).expect_err(name);
            assert!(
                matches!(
                    error,
                    NetworkError::InvalidConfig(_) | NetworkError::InvalidSnapshot(_)
                ),
                "{name}: {error}"
            );
            if name == "fusion width" {
                assert!(
                    error.to_string().contains("does not fit"),
                    "{name}: {error}"
                );
            }
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn exports_refuse_what_they_would_drop() {
        let plain = || tiny().moe_layers([]);
        let models = [
            (
                "loop",
                plain()
                    .looping(LoopConfig {
                        start: 1,
                        len: 1,
                        count: 2,
                    })
                    .build()
                    .unwrap(),
            ),
            ("window", plain().attention_window(Some(4)).build().unwrap()),
            (
                "memory",
                plain()
                    .ngram_memory(memory_config(vec![1]))
                    .build()
                    .unwrap(),
            ),
            ("depth routing", attention_routed_memory(mor_config())),
        ];
        for (name, mut model) in models {
            let dir = a8_path(&format!("hf_{name}"));
            let gguf = a8_path(&format!("{name}.gguf"));
            let onnx = a8_path(&format!("{name}.onnx"));
            for result in [
                model.save_hf(&dir),
                model.save_gguf(&gguf, false),
                model.save_onnx(&onnx, 4),
            ] {
                assert!(
                    matches!(result, Err(NetworkError::InvalidConfig(_))),
                    "{name}: {result:?}"
                );
            }
            assert!(!dir.exists() && !gguf.exists() && !onnx.exists());
        }
    }

    #[test]
    fn add_lora_refuses_routed_and_memory_models_and_keeps_a_loop() {
        let lora = LoraConfig {
            rank: 2,
            alpha: 4.0,
            seed: 3,
        };
        for mut model in [
            tiny()
                .moe_layers([])
                .ngram_memory(memory_config(vec![1]))
                .build()
                .unwrap(),
            attention_routed_memory(mor_config()),
        ] {
            let result = model.add_lora(lora);
            assert!(
                matches!(result, Err(NetworkError::InvalidConfig(_))),
                "{result:?}"
            );
            assert!(model.config.lora.is_none());
        }
        let mut model = tiny()
            .attention_window(Some(4))
            .moe_layers([1])
            .looping(LoopConfig {
                start: 1,
                len: 1,
                count: 2,
            })
            .build()
            .unwrap();
        let ids = [&[3u32, 8, 1, 5, 2, 9][..]];
        let before = model.forward_train(&ids).unwrap().0;
        model.add_lora(lora).unwrap();
        assert_eq!(model.forward_train(&ids).unwrap().0.data, before.data);
    }

    #[test]
    fn quantize_keeps_a_routed_memory_model_close() {
        let model = attention_routed_memory(mor_config());
        let memory = NgramMemory::new(model.config.ngram_memory.clone().unwrap(), 24).unwrap();
        let before = memory_logits(&model, &memory);
        for (four_bit, bound) in [(false, 0.05), (true, 0.2)] {
            let mut model = model.clone();
            if four_bit {
                model
                    .quantize_4bit(crate::quantized::Codebook::Nf4)
                    .unwrap();
            } else {
                model.quantize().unwrap();
            }
            let after = memory_logits(&model, &memory);
            let worst = before
                .data
                .iter()
                .zip(&after.data)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(worst < bound, "four_bit {four_bit}: {worst}");
        }
    }

    /// `load_json` cannot read a quantized model or a quantized LoRA base
    /// back, so `save_json` refuses both before it creates the file.
    #[test]
    fn save_json_refuses_a_quantized_model_and_a_quantized_lora_base() {
        let mut quantized = tiny().build().unwrap();
        quantized.quantize().unwrap();
        let mut base = tiny().build().unwrap();
        base.add_lora(LoraConfig::new(2)).unwrap();
        base.quantize_lora_base().unwrap();
        for (label, model) in [("quantized", quantized), ("base", base)] {
            let path = a8_path(&format!("quantized_{label}.json"));
            let _ = std::fs::remove_file(&path);
            assert!(model.save_json(&path).is_err(), "{label}");
            assert!(!path.exists(), "{label}");
        }
    }

    #[test]
    fn a_memory_file_of_another_config_is_refused() {
        let (model, memory) = routed_memory();
        assert!(model.check_ngram_memory(&memory).is_ok());
        let other = NgramMemory::new(
            NgramMemoryConfig {
                seed: 12,
                ..model.config.ngram_memory.clone().unwrap()
            },
            24,
        )
        .unwrap();
        assert!(model.check_ngram_memory(&other).is_err());
        let wider_vocab = NgramMemory::new(model.config.ngram_memory.clone().unwrap(), 25).unwrap();
        assert!(model.check_ngram_memory(&wider_vocab).is_err());
        let mut sampler = crate::sampling::Sampler::greedy();
        assert!(
            model
                .generate_memory(&other, &[3, 8], 2, &mut sampler)
                .is_err()
        );
        assert!(
            model
                .generate_memory(&memory, &[3, 8], 2, &mut sampler)
                .is_ok()
        );
        let plain = tiny().build().unwrap();
        assert!(plain.check_ngram_memory(&memory).is_err());
    }

    #[cfg(feature = "xla")]
    #[test]
    fn to_xla_refuses_a_looped_moe_before_loading_a_plugin() {
        let mut model = tiny()
            .moe_layers([1])
            .looping(LoopConfig {
                start: 1,
                len: 1,
                count: 2,
            })
            .build()
            .unwrap();
        let result = model.to_xla("/nonexistent/plugin.so");
        assert!(
            matches!(result, Err(NetworkError::InvalidConfig(_))),
            "{result:?}"
        );
    }
}
