//! Multi-token prediction (DeepSeek-V3 style), the host reference.
//!
//! One module, applied recurrently at depths `k = 1..D` on top of the trunk:
//!
//! ```text
//! z^k = W_p [ RMSNorm_a(h^{k-1}) ; RMSNorm_b(E[t_{i+k}]) ]   2d -> d, h^0 = trunk output
//! h^k = Block(z^k)                                           causal, position i for RoPE
//! logits = LMHead(RMSNorm_final(h^k))  ->  target t_{i+k+1}
//! ```
//!
//! The final norm, the embedding and the LM head are the trunk's own; the
//! loss assembly lives in [`TransformerLm`](crate::transformer::TransformerLm).

use crate::batch::{Layout, TokenBatch};
use crate::gated_delta::{columns, concat_columns};
use crate::matrix::Matrix;
use crate::mixer::{Mixer, MixerKind, MixerState};
use crate::mla::Mla;
use crate::network::NetworkError;
use crate::norm::RmsNorm;
use crate::param::{Linear, Param};
use crate::rope::Rope;
use crate::transformer::TransformerConfig;
use crate::transformer_block::{FeedForward, TransformerBlock, TransformerBlockCache};
use rand::rngs::StdRng;
use serde::{Deserialize, Serialize};

/// The shape of the MTP head and how much its loss counts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct MtpConfig {
    /// How many tokens past the next one the head predicts, `D`.
    pub depth: usize,
    /// The mixer of the head's block: `Mla` (needs `TransformerConfig::mla`)
    /// or `Attention`.
    pub mixer: MixerKind,
    /// `lambda`: the training loss is `L_main + lambda * mean_k L_k`.
    /// Changeable at run time through
    /// [`TransformerLm::set_mtp_loss_weight`](crate::transformer::TransformerLm::set_mtp_loss_weight).
    pub loss_weight: f32,
}

impl MtpConfig {
    pub fn new(depth: usize, mixer: MixerKind, loss_weight: f32) -> Self {
        Self {
            depth,
            mixer,
            loss_weight,
        }
    }

    pub fn validate(&self) -> Result<(), NetworkError> {
        if !(1..=MAX_DEPTH).contains(&self.depth) {
            return Err(NetworkError::InvalidConfig(format!(
                "mtp depth must be 1 to {MAX_DEPTH}, got {}",
                self.depth
            )));
        }
        if !self.loss_weight.is_finite() || self.loss_weight < 0.0 {
            return Err(NetworkError::InvalidConfig(format!(
                "mtp loss_weight must be finite and non-negative, got {}",
                self.loss_weight
            )));
        }
        if !matches!(self.mixer, MixerKind::Attention | MixerKind::Mla) {
            return Err(NetworkError::InvalidConfig(format!(
                "an mtp block with a {:?} mixer is not built yet",
                self.mixer
            )));
        }
        Ok(())
    }
}

/// Deepest head `validate` accepts. Each depth runs the block once more per
/// step; past a handful the drafts are rarely accepted anyway.
pub const MAX_DEPTH: usize = 16;

/// Depth 2, MLA, weight 0.3: the Kaze-T-v0.2 head.
impl Default for MtpConfig {
    fn default() -> Self {
        Self::new(2, MixerKind::Mla, 0.3)
    }
}

/// The MTP module: two input norms, the `2d -> d` projection and one block
/// with a dense SwiGLU of the trunk's `d_ff`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MtpHead {
    /// `RMSNorm_a`, on the previous depth's hidden state.
    pub hidden_norm: RmsNorm,
    /// `RMSNorm_b`, on the embedding of the token `k` ahead.
    pub embedding_norm: RmsNorm,
    /// `W_p`, `2d -> d`, input laid out `[hidden ; embedding]`.
    pub projection: Linear,
    pub block: TransformerBlock,
}

/// What [`MtpHead::backward`] needs from one depth's forward.
#[derive(Clone, Debug)]
pub(crate) struct MtpCache {
    hidden: Matrix,
    embedded: Matrix,
    joined: Matrix,
    block: TransformerBlockCache,
}

impl MtpHead {
    /// `config.mtp` and its mixer's dependencies are validated already.
    pub(crate) fn new(
        config: &TransformerConfig,
        mtp: &MtpConfig,
        rng: &mut StdRng,
    ) -> Result<Self, NetworkError> {
        let d_model = config.d_model;
        let eps = config.rmsnorm_eps;
        let projection = Linear::new(2 * d_model, d_model, rng);
        let feed_forward = FeedForward::swiglu(d_model, config.d_ff, rng);
        let block = match (mtp.mixer, &config.mla) {
            (MixerKind::Mla, Some(mla)) => {
                let mut mla = Mla::new(mla, d_model, config.max_seq_len, config.rope_base, rng)?;
                mla.latent_norm.eps = eps;
                TransformerBlock::with_mixer(Mixer::Mla(mla), feed_forward, eps)
            }
            _ => TransformerBlock::new(
                d_model,
                config.n_heads,
                config.n_kv_heads,
                config.head_dim,
                Rope::scaled(
                    config.head_dim,
                    config.max_seq_len,
                    config.rope_base,
                    config.rope_scaling,
                )?,
                feed_forward,
                eps,
                rng,
            )?,
        };
        let mut block = block;
        if let Mixer::Attention(attention) = &mut block.mixer {
            attention.set_window(config.attention_window);
        }
        Ok(Self {
            hidden_norm: RmsNorm::new(d_model, eps),
            embedding_norm: RmsNorm::new(d_model, eps),
            projection,
            block,
        })
    }

    /// One depth: `h^{k-1}` and `E[t_{i+k}]` in, `h^k` out.
    pub(crate) fn forward_train(
        &self,
        hidden: &Matrix,
        embedded: &Matrix,
        layout: Layout<'_>,
    ) -> Result<(Matrix, MtpCache), NetworkError> {
        let joined = concat_columns(&[
            &self.hidden_norm.forward(hidden),
            &self.embedding_norm.forward(embedded),
        ]);
        let (output, block) =
            self.block
                .forward_train(&self.projection.forward(&joined), layout, 0)?;
        Ok((
            output,
            MtpCache {
                hidden: hidden.clone(),
                embedded: embedded.clone(),
                joined,
                block,
            },
        ))
    }

    /// [`forward_train`](Self::forward_train) for decoding: the rows
    /// continue the positions `state` holds.
    pub(crate) fn forward_cached(
        &self,
        hidden: &Matrix,
        embedded: &Matrix,
        state: &mut MixerState,
    ) -> Result<Matrix, NetworkError> {
        let joined = concat_columns(&[
            &self.hidden_norm.forward(hidden),
            &self.embedding_norm.forward(embedded),
        ]);
        self.block
            .forward_cached(&self.projection.forward(&joined), state, 0)
    }

    /// Accumulates the head's gradients and returns `dL/dh^{k-1}` and
    /// `dL/dE[t_{i+k}]`.
    pub(crate) fn backward(
        &mut self,
        cache: &MtpCache,
        grad_output: &Matrix,
    ) -> Result<(Matrix, Matrix), NetworkError> {
        let grad_projected = self.block.backward(&cache.block, grad_output)?;
        let grad_joined = self.projection.backward(&cache.joined, &grad_projected);
        let left = cache.hidden.cols;
        let grad_hidden = columns(&grad_joined, 0, left);
        let grad_embedded = columns(&grad_joined, left, grad_joined.cols - left);
        Ok((
            self.hidden_norm.backward(&cache.hidden, &grad_hidden),
            self.embedding_norm
                .backward(&cache.embedded, &grad_embedded),
        ))
    }

    pub(crate) fn linears_mut(&mut self) -> Vec<&mut Linear> {
        let mut linears = vec![&mut self.projection];
        linears.extend(self.block.linears_mut());
        linears
    }

    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        let mut params = self.hidden_norm.params_mut();
        params.extend(self.embedding_norm.params_mut());
        params.extend(self.projection.params_mut());
        params.extend(self.block.params_mut());
        params
    }

    pub fn num_parameters(&self) -> usize {
        self.hidden_norm.weight.len()
            + self.embedding_norm.weight.len()
            + self.projection.weight.len()
            + self.block.num_parameters()
    }
}

/// Depth `depth`'s input ids: row `i` reads `t_{i+depth}`, 0 past the end of
/// its sequence (those rows have no target, and causal mixing keeps them from
/// reaching a row that does).
pub(crate) fn inputs(batch: &TokenBatch, depth: usize) -> Vec<u32> {
    let seq_len = batch.seq_len();
    (0..batch.rows())
        .map(|row| {
            let length = batch.lengths()[row / seq_len];
            if row % seq_len + depth < length {
                batch.ids()[row + depth]
            } else {
                0
            }
        })
        .collect()
}

/// Depth `depth`'s targets: row `i` predicts `t_{i+depth+1}` where the batch
/// supervises that token.
pub(crate) fn targets(batch: &TokenBatch, depth: usize) -> Vec<Option<u32>> {
    (0..batch.rows())
        .map(|row| batch.target_ahead(row, depth + 1))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mla::MlaConfig;
    use crate::transformer::{Precision, TransformerBuilder, TransformerLm};

    fn trunk() -> TransformerBuilder {
        TransformerLm::builder()
            .vocab_size(24)
            .d_model(16)
            .n_layers(2)
            .heads(4, 2, 4)
            .d_ff(32)
            .moe_layers(0..0)
            .max_seq_len(32)
            .mla(MlaConfig::new(2, 4, 4, 8, 6))
            .seed(7)
    }

    fn with_mtp(loss_weight: f32) -> TransformerLm {
        trunk()
            .mtp(MtpConfig::new(2, MixerKind::Mla, loss_weight))
            .build()
            .unwrap()
    }

    fn grads(model: &mut TransformerLm) -> Vec<Vec<f32>> {
        model
            .params_mut()
            .iter()
            .map(|param| param.grad.data.clone())
            .collect()
    }

    type Probe = fn(&mut TransformerLm) -> &mut Param;

    #[test]
    fn mtp_loss_gradient_matches_finite_differences() {
        let weight = 1.0;
        let mut model = with_mtp(weight);
        let batch = TokenBatch::new(&[[3u32, 8, 1, 5, 2, 9, 4]]).unwrap();
        model.zero_grad();
        let reported = model.accumulate_step(&batch).unwrap();
        assert!(reported.mtp_loss > 0.0);

        let loss = |model: &TransformerLm| {
            let loss = model.evaluate(&batch).unwrap();
            loss.lm_loss + weight * loss.mtp_loss
        };
        let probes: [(&str, Probe); 5] = [
            ("projection", |m| {
                &mut m.mtp.as_mut().unwrap().projection.weight
            }),
            ("embedding norm", |m| {
                &mut m.mtp.as_mut().unwrap().embedding_norm.weight
            }),
            ("block query", |m| {
                &mut m
                    .mtp
                    .as_mut()
                    .unwrap()
                    .block
                    .linears_mut()
                    .into_iter()
                    .next()
                    .unwrap()
                    .weight
            }),
            // Into h: the trunk's last projection feeds the head too.
            ("trunk", |m| {
                &mut m.blocks[1].linears_mut().into_iter().last().unwrap().weight
            }),
            ("embedding", |m| &mut m.embedding.weight),
        ];
        let epsilon = 1e-3;
        for (name, probe) in probes {
            let analytic = probe(&mut model).grad.data.clone();
            let length = analytic.len();
            for index in (0..length).step_by(length.div_ceil(12)) {
                let mut high = model.clone();
                probe(&mut high).value.data[index] += epsilon;
                let mut low = model.clone();
                probe(&mut low).value.data[index] -= epsilon;
                let numeric = (loss(&high) - loss(&low)) / (2.0 * epsilon);
                assert!(
                    (analytic[index] - numeric).abs() < 2e-2,
                    "{name}[{index}]: {} vs {numeric}",
                    analytic[index]
                );
            }
        }
    }

    #[test]
    fn mtp_targets_are_shifted_by_depth() {
        let sequence: Vec<u32> = (0..10).collect();
        let batch = TokenBatch::new(&[&sequence[..], &sequence[..6]]).unwrap();
        for depth in 1..=3 {
            let inputs = inputs(&batch, depth);
            let targets = targets(&batch, depth);
            for (sequence, length) in [(0, 10), (1, 6)] {
                for i in 0..10 {
                    let row = sequence * 10 + i;
                    // A head that copies its input embedding forward by one
                    // predicts exactly the target: input t_{i+k}, target t_{i+k+1}.
                    let expected = (i + depth + 1 < length).then_some((i + depth + 1) as u32);
                    assert_eq!(targets[row], expected, "depth {depth} row {row}");
                    if let Some(target) = expected {
                        assert_eq!(inputs[row] + 1, target);
                    }
                }
            }
        }
    }

    #[test]
    fn a_zero_mtp_weight_leaves_the_trunk_gradient_unchanged() {
        let batch = TokenBatch::new(&[[3u32, 8, 1, 5, 2, 9], [4, 4, 7, 1, 0, 2]]).unwrap();
        let mut plain = trunk().build().unwrap();
        let mut headed = with_mtp(0.0);
        assert_eq!(plain.blocks, headed.blocks);

        plain.zero_grad();
        let plain_loss = plain.accumulate_step(&batch).unwrap();
        headed.zero_grad();
        let headed_loss = headed.accumulate_step(&batch).unwrap();

        assert_eq!(plain_loss.lm_loss, headed_loss.lm_loss);
        assert_eq!(plain_loss.mtp_loss, 0.0);
        assert!(headed_loss.mtp_loss > 0.0);
        let plain_grads = grads(&mut plain);
        let headed_grads = grads(&mut headed);
        assert_eq!(plain_grads[..], headed_grads[..plain_grads.len()]);
    }

    #[test]
    fn mtp_respects_the_supervised_mask() {
        let ids = [3u32, 8, 1, 5, 2, 9, 4, 7];
        let mask = [false, false, false, false, false, true, true, false];
        let batch = TokenBatch::new(&[ids])
            .unwrap()
            .with_loss_mask(&mask)
            .unwrap();
        for depth in 1..=2 {
            for (row, target) in targets(&batch, depth).into_iter().enumerate() {
                let ahead = row + depth + 1;
                let expected = (ahead < ids.len() && mask[ahead]).then(|| ids[ahead]);
                assert_eq!(target, expected, "depth {depth} row {row}");
            }
        }

        // Token 1 alone supervised: the trunk predicts it from row 0, and no
        // depth has a row two or more tokens before it, so the head learns
        // nothing.
        let mut only_second = [false; 8];
        only_second[1] = true;
        let batch = TokenBatch::new(&[ids])
            .unwrap()
            .with_loss_mask(&only_second)
            .unwrap();
        let mut model = with_mtp(0.3);
        model.zero_grad();
        let loss = model.accumulate_step(&batch).unwrap();
        assert_eq!(loss.mtp_loss, 0.0);
        let head = model.mtp.as_mut().unwrap();
        assert!(
            head.params_mut()
                .iter()
                .all(|p| p.grad.data.iter().all(|&g| g == 0.0))
        );
    }

    #[test]
    fn an_mtp_model_round_trips_and_drops_its_head() {
        let mut model = with_mtp(0.3);
        let path = std::env::temp_dir().join("rusting_brain_mtp_round_trip.rbw");
        model.save_bin(&path, Precision::F32).unwrap();
        let mut restored = TransformerLm::load_bin(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(restored, model);
        let json = serde_json::to_string(&model).unwrap();
        assert_eq!(serde_json::from_str::<TransformerLm>(&json).unwrap(), model);

        // Serving drops the head: what is left is the model built without one.
        restored.remove_mtp();
        assert_eq!(restored, trunk().build().unwrap());
    }

    #[test]
    fn a_config_without_mtp_builds_as_before() {
        let plain = trunk().build().unwrap();
        let headed = with_mtp(0.3);
        assert!(plain.mtp.is_none());
        assert_eq!(plain.embedding, headed.embedding);
        assert_eq!(plain.blocks, headed.blocks);
        assert_eq!(plain.parameter_counts(), plain.config.parameter_counts());
        assert_eq!(headed.parameter_counts(), headed.config.parameter_counts());
        let head = headed.mtp.as_ref().unwrap().num_parameters();
        assert_eq!(
            headed.parameter_counts().total,
            plain.parameter_counts().total + head
        );

        // A config written before `mtp` existed reads as no head.
        let mut json = serde_json::to_value(&plain.config).unwrap();
        json.as_object_mut().unwrap().remove("mtp");
        let config: TransformerConfig = serde_json::from_value(json).unwrap();
        assert_eq!(config.mtp, None);
    }

    #[test]
    fn the_kaze_mtp_head_has_the_planned_size() {
        let mut config = TransformerConfig {
            vocab_size: 1,
            d_model: 1024,
            n_layers: 1,
            d_ff: 4096,
            moe_layers: Vec::new(),
            ..TransformerConfig::default()
        };
        let without = config.parameter_counts().total;
        config.mla = Some(MlaConfig::kaze());
        config.mtp = Some(MtpConfig::default());
        assert_eq!(config.parameter_counts().total - without, 17_502_464);
    }

    #[test]
    fn mtp_every_skips_the_head_between_its_steps() {
        let batch = TokenBatch::new(&[[3u32, 8, 1, 5, 2, 9]]).unwrap();
        let mut model = with_mtp(0.3);
        model.set_mtp_every(2);
        let runs: Vec<bool> = (0..4)
            .map(|_| model.accumulate_step(&batch).unwrap().mtp_loss > 0.0)
            .collect();
        assert_eq!(runs, [true, false, true, false]);

        model.set_mtp_loss_weight(0.5);
        assert_eq!(model.config.mtp.as_ref().unwrap().loss_weight, 0.5);
    }

    #[test]
    fn an_mtp_config_is_validated() {
        let build = |config: MtpConfig| trunk().mtp(config).build();
        assert!(build(MtpConfig::new(0, MixerKind::Mla, 0.3)).is_err());
        assert!(build(MtpConfig::new(MAX_DEPTH + 1, MixerKind::Mla, 0.3)).is_err());
        assert!(build(MtpConfig::new(usize::MAX, MixerKind::Mla, 0.3)).is_err());
        assert!(build(MtpConfig::new(1, MixerKind::Mla, -1.0)).is_err());
        assert!(build(MtpConfig::new(1, MixerKind::GatedDelta, 0.3)).is_err());
        assert!(build(MtpConfig::new(1, MixerKind::Attention, 0.3)).is_ok());
        let no_mla = TransformerLm::builder()
            .vocab_size(24)
            .d_model(16)
            .n_layers(1)
            .heads(4, 2, 4)
            .moe_layers(0..0)
            .mtp(MtpConfig::default());
        assert!(no_mla.build().is_err());
    }

    #[test]
    fn self_speculative_output_equals_greedy_output() {
        let model = trunk()
            .vocab_size(6)
            .n_layers(3)
            .mixers([MixerKind::Mla, MixerKind::GatedDelta, MixerKind::Attention])
            .gated_delta(crate::gated_delta::GatedDeltaConfig {
                n_heads: 2,
                key_dim: 4,
                value_dim: 6,
                gate_rank: 3,
                chunk: 4,
                ..Default::default()
            })
            .mtp(MtpConfig::new(3, MixerKind::Mla, 0.3))
            .build()
            .unwrap();
        let (mut drafted, mut accepted) = (0, 0);
        for seed in 0..20u32 {
            let prompt: Vec<u32> = (0..1 + seed % 7).map(|i| (seed * 5 + i * 3) % 6).collect();
            let greedy = model
                .generate(&prompt, 16, &mut crate::Sampler::greedy())
                .unwrap();
            // Every other prompt stops on an id; the stop id is kept.
            let stop = (seed % 2 == 1).then_some(seed % 6);
            let expected = match stop.and_then(|id| greedy.iter().position(|&g| g == id)) {
                Some(at) => greedy[..=at].to_vec(),
                None => greedy,
            };
            let (output, d, a) = model.self_speculative(&prompt, 16, stop).unwrap();
            assert_eq!(output, expected, "prompt {prompt:?}");
            (drafted, accepted) = (drafted + d, accepted + a);
        }
        // Both an accepted and a rejected draft are exercised.
        assert!(
            0 < accepted && accepted < drafted,
            "{accepted} of {drafted}"
        );
    }

    /// A window of 2 drops cached positions from the first prompt on, so a
    /// rejected draft cannot be cut away in the trunk or in the head's
    /// attention block: both fall back and the output stays greedy.
    #[test]
    fn windowed_self_speculative_output_equals_greedy_output() {
        let model = trunk()
            .vocab_size(6)
            .n_layers(2)
            .mixers([MixerKind::Attention, MixerKind::GatedDelta])
            .gated_delta(crate::gated_delta::GatedDeltaConfig {
                n_heads: 2,
                key_dim: 4,
                value_dim: 6,
                gate_rank: 3,
                chunk: 4,
                ..Default::default()
            })
            .attention_window(Some(2))
            .mtp(MtpConfig::new(3, MixerKind::Attention, 0.3))
            .build()
            .unwrap();
        let (mut drafted, mut accepted) = (0, 0);
        for seed in 0..20u32 {
            let prompt: Vec<u32> = (0..1 + seed % 7).map(|i| (seed * 5 + i * 3) % 6).collect();
            let greedy = model
                .generate(&prompt, 16, &mut crate::Sampler::greedy())
                .unwrap();
            let (output, d, a) = model.self_speculative(&prompt, 16, None).unwrap();
            assert_eq!(output, greedy, "prompt {prompt:?}");
            (drafted, accepted) = (drafted + d, accepted + a);
        }
        assert!(
            0 < accepted && accepted < drafted,
            "{accepted} of {drafted}"
        );
    }
}
