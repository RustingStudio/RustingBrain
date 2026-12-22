//! One decoder block: pre-norm attention, then a pre-norm feed-forward.
//!
//! Both sub-layers are residual, so a block is
//! `x + s * attn(norm(x))` followed by `y + s * ffn(norm(y))`, `s` being the
//! block's residual scale: one outside Progressive Residual Warmup.

use crate::attention::MultiHeadAttention;
use crate::batch::Layout;
use crate::ffn::{GeluMlp, GeluMlpCache, SwiGlu, SwiGluCache};
use crate::matrix::Matrix;
use crate::mixer::{Mixer, MixerCache, MixerState};
use crate::moe::{MoeCache, MoeConfig, MoeLayer};
use crate::network::NetworkError;
use crate::param::{Linear, Param};
use crate::rope::Rope;
use rand::rngs::StdRng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

use crate::norm::RmsNorm;

/// The feed-forward half of a block.
///
/// Real MoE models keep the first few layers dense, so this is selected per
/// layer rather than per model.
// The dense variants are the hot path, so they stay inline; only the much
// larger MoE layer is boxed.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub enum FeedForward {
    SwiGlu(SwiGlu),
    Gelu(GeluMlp),
    Moe(Box<MoeLayer>),
}

#[derive(Clone, Debug)]
pub enum FeedForwardCache {
    SwiGlu(SwiGluCache),
    Gelu(GeluMlpCache),
    Moe(Box<MoeCache>),
}

impl FeedForward {
    pub fn swiglu(d_model: usize, d_ff: usize, rng: &mut StdRng) -> Self {
        Self::SwiGlu(SwiGlu::new(d_model, d_ff, rng))
    }

    pub fn gelu(d_model: usize, d_ff: usize, rng: &mut StdRng) -> Self {
        Self::Gelu(GeluMlp::new(d_model, d_ff, rng))
    }

    pub fn moe(d_model: usize, config: MoeConfig, rng: &mut StdRng) -> Result<Self, NetworkError> {
        Ok(Self::Moe(Box::new(MoeLayer::new(d_model, config, rng)?)))
    }

    pub fn is_moe(&self) -> bool {
        matches!(self, Self::Moe(_))
    }

    /// `pass` is the loop pass, which picks a MoE router matrix; 0 outside a
    /// loop and ignored by the dense variants.
    pub fn forward(&self, input: &Matrix, pass: usize) -> Result<Matrix, NetworkError> {
        Ok(match self {
            Self::SwiGlu(ffn) => ffn.forward(input),
            Self::Gelu(ffn) => ffn.forward(input),
            Self::Moe(ffn) => ffn.forward(input, pass)?,
        })
    }

    pub fn forward_train(
        &self,
        input: &Matrix,
        layout: Layout<'_>,
        pass: usize,
    ) -> Result<(Matrix, FeedForwardCache), NetworkError> {
        Ok(match self {
            Self::SwiGlu(ffn) => {
                let (output, cache) = ffn.forward_train(input);
                (output, FeedForwardCache::SwiGlu(cache))
            }
            Self::Gelu(ffn) => {
                let (output, cache) = ffn.forward_train(input);
                (output, FeedForwardCache::Gelu(cache))
            }
            Self::Moe(ffn) => {
                let (output, cache) = ffn.forward_train(input, layout, pass)?;
                (output, FeedForwardCache::Moe(Box::new(cache)))
            }
        })
    }

    pub fn backward(&mut self, cache: &FeedForwardCache, grad_output: &Matrix) -> Matrix {
        match (self, cache) {
            (Self::SwiGlu(ffn), FeedForwardCache::SwiGlu(cache)) => {
                ffn.backward(cache, grad_output)
            }
            (Self::Gelu(ffn), FeedForwardCache::Gelu(cache)) => ffn.backward(cache, grad_output),
            (Self::Moe(ffn), FeedForwardCache::Moe(cache)) => ffn.backward(cache, grad_output),
            _ => panic!("feed-forward cache does not match the layer that produced it"),
        }
    }

    pub(crate) fn linears_mut(&mut self) -> Vec<&mut Linear> {
        match self {
            Self::SwiGlu(ffn) => ffn.linears_mut(),
            Self::Gelu(ffn) => ffn.linears_mut(),
            Self::Moe(ffn) => ffn.linears_mut(),
        }
    }

    /// [`FeedForward::linears_mut`] minus anything an adapter should not go on.
    pub(crate) fn lora_linears_mut(&mut self) -> Vec<&mut Linear> {
        match self {
            Self::SwiGlu(ffn) => ffn.linears_mut(),
            Self::Gelu(ffn) => ffn.linears_mut(),
            Self::Moe(ffn) => ffn.lora_linears_mut(),
        }
    }

    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        match self {
            Self::SwiGlu(ffn) => ffn.params_mut(),
            Self::Gelu(ffn) => ffn.params_mut(),
            Self::Moe(ffn) => ffn.params_mut(),
        }
    }

    pub fn num_parameters(&self) -> usize {
        match self {
            Self::SwiGlu(ffn) => ffn.num_parameters(),
            Self::Gelu(ffn) => ffn.num_parameters(),
            Self::Moe(ffn) => ffn.num_parameters(),
        }
    }

    /// Weights one token multiplies against. Equal to
    /// [`FeedForward::num_parameters`] for the dense variants.
    pub fn active_parameters(&self) -> usize {
        match self {
            Self::Moe(ffn) => ffn.active_parameters(),
            other => other.num_parameters(),
        }
    }
}

impl FeedForwardCache {
    /// Auxiliary losses to add to the language-modelling loss. Zero for a dense
    /// feed-forward.
    pub fn auxiliary_loss(&self) -> f32 {
        match self {
            Self::Moe(cache) => cache.auxiliary_loss(),
            _ => 0.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TransformerBlockCache {
    input: Matrix,
    mixer: MixerCache,
    residual: Matrix,
    feed_forward: FeedForwardCache,
}

impl TransformerBlockCache {
    pub fn auxiliary_loss(&self) -> f32 {
        self.feed_forward.auxiliary_loss()
    }

    /// [`MoeCache::load_fractions`] for a MoE block, `None` for a dense one.
    pub fn expert_loads(&self) -> Option<Vec<f32>> {
        match &self.feed_forward {
            FeedForwardCache::Moe(cache) => Some(cache.load_fractions()),
            _ => None,
        }
    }

    pub(crate) fn moe_cache_mut(&mut self) -> Option<&mut MoeCache> {
        match &mut self.feed_forward {
            FeedForwardCache::Moe(cache) => Some(cache),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TransformerBlock {
    pub attention_norm: RmsNorm,
    /// Serialized under its 5.1 name, so old JSON models load as they are.
    #[serde(rename = "attention")]
    pub mixer: Mixer,
    pub feed_forward_norm: RmsNorm,
    pub feed_forward: FeedForward,
    /// The factor on both residual branches, set through
    /// [`TransformerLm::set_residual_scales`](crate::transformer::TransformerLm::set_residual_scales).
    /// Run state, so never serialized: a restored block comes back at one.
    #[serde(skip, default = "unit_scale")]
    pub(crate) residual_scale: f32,
}

fn unit_scale() -> f32 {
    1.0
}

impl TransformerBlock {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rope: Rope,
        feed_forward: FeedForward,
        rmsnorm_eps: f32,
        rng: &mut StdRng,
    ) -> Result<Self, NetworkError> {
        let attention =
            MultiHeadAttention::new(d_model, num_heads, num_kv_heads, head_dim, rope, rng)?;
        Ok(Self::with_mixer(
            Mixer::Attention(attention),
            feed_forward,
            rmsnorm_eps,
        ))
    }

    /// A block around any mixer, both norms at `rmsnorm_eps`.
    pub fn with_mixer(mixer: Mixer, feed_forward: FeedForward, rmsnorm_eps: f32) -> Self {
        let d_model = mixer.d_model();
        Self {
            attention_norm: RmsNorm::new(d_model, rmsnorm_eps),
            mixer,
            feed_forward_norm: RmsNorm::new(d_model, rmsnorm_eps),
            feed_forward,
            residual_scale: 1.0,
        }
    }

    pub fn d_model(&self) -> usize {
        self.mixer.d_model()
    }

    /// The block's attention. Image and shape models only ever build
    /// attention blocks, so another mixer here is a bug in the caller.
    pub fn attention(&self) -> &MultiHeadAttention {
        match &self.mixer {
            Mixer::Attention(attention) => attention,
            #[allow(unreachable_patterns)]
            other => panic!("expected an attention block, found {:?}", other.kind()),
        }
    }

    pub fn attention_mut(&mut self) -> &mut MultiHeadAttention {
        match &mut self.mixer {
            Mixer::Attention(attention) => attention,
            #[allow(unreachable_patterns)]
            other => panic!("expected an attention block, found {:?}", other.kind()),
        }
    }

    /// `pass` is the loop pass this block runs as, 0 outside a loop.
    pub fn forward_train(
        &self,
        input: &Matrix,
        layout: Layout<'_>,
        pass: usize,
    ) -> Result<(Matrix, TransformerBlockCache), NetworkError> {
        self.forward_train_with(input, layout, layout, pass, None)
    }

    /// The block with the mixer over the rows `layout` marks valid, each
    /// sequence continuing from its state in `states` when given (see
    /// [`Mixer::forward_train_carried`]), and the
    /// feed-forward over those `ffn_layout` does, a subset: a depth-routed
    /// pass whose read-only rows are keys and state writers only. The other
    /// rows' outputs are not to be read.
    pub(crate) fn forward_train_with(
        &self,
        input: &Matrix,
        layout: Layout<'_>,
        ffn_layout: Layout<'_>,
        pass: usize,
        states: Option<&mut [&mut MixerState]>,
    ) -> Result<(Matrix, TransformerBlockCache), NetworkError> {
        let attention_normed = self.attention_norm.forward(input);
        let (attended, mixer) = match states {
            Some(states) => self
                .mixer
                .forward_train_carried(&attention_normed, layout, states)?,
            None => self.mixer.forward_train(&attention_normed, layout)?,
        };

        let mut residual = attended;
        join(&mut residual, input, self.residual_scale);

        let feed_forward_normed = self.feed_forward_norm.forward(&residual);
        let (projected, feed_forward) =
            self.feed_forward
                .forward_train(&feed_forward_normed, ffn_layout, pass)?;

        let mut output = projected;
        join(&mut output, &residual, self.residual_scale);

        Ok((
            output,
            TransformerBlockCache {
                input: input.clone(),
                mixer,
                residual,
                feed_forward,
            },
        ))
    }

    /// The mixer's writes alone of `input`'s `layout`-valid rows into
    /// `states`: keys and values, or state updates. Its output is dropped.
    pub(crate) fn write_carried(
        &self,
        input: &Matrix,
        layout: Layout<'_>,
        states: &mut [&mut MixerState],
    ) -> Result<(), NetworkError> {
        let attention_normed = self.attention_norm.forward(input);
        self.mixer
            .forward_train_carried(&attention_normed, layout, states)?;
        Ok(())
    }

    /// [`write_carried`](Self::write_carried) for generation: `input`'s rows
    /// join `state` and nothing is returned.
    // ponytail: runs the whole cached mixer and drops its output; a
    // projections-only write saves the query and scores if decode time shows it.
    pub(crate) fn write_cached(
        &self,
        input: &Matrix,
        state: &mut MixerState,
    ) -> Result<(), NetworkError> {
        let attention_normed = self.attention_norm.forward(input);
        self.mixer.forward_cached(&attention_normed, state)?;
        Ok(())
    }

    /// Incremental forward against a key/value cache, for generation.
    pub fn forward_cached(
        &self,
        input: &Matrix,
        state: &mut MixerState,
        pass: usize,
    ) -> Result<Matrix, NetworkError> {
        let attention_normed = self.attention_norm.forward(input);
        let mut residual = self.mixer.forward_cached(&attention_normed, state)?;
        join(&mut residual, input, self.residual_scale);

        let feed_forward_normed = self.feed_forward_norm.forward(&residual);
        let mut output = self.feed_forward.forward(&feed_forward_normed, pass)?;
        join(&mut output, &residual, self.residual_scale);

        Ok(output)
    }

    pub fn backward(
        &mut self,
        cache: &TransformerBlockCache,
        grad_output: &Matrix,
    ) -> Result<Matrix, NetworkError> {
        // A branch sees the upstream gradient times its residual scale.
        // Everything behind it is linear in that gradient, so its weights and
        // its input pick the factor up from here, while a routed layer's
        // auxiliary losses, which never crossed the scaled add, do not.
        let scale = self.residual_scale;
        let grad_projected = self
            .feed_forward
            .backward(&cache.feed_forward, &scaled(grad_output, scale));
        let mut grad_residual = self
            .feed_forward_norm
            .backward(&cache.residual, &grad_projected);
        // The residual connection passes the upstream gradient through
        // untouched alongside the branch gradient.
        join(&mut grad_residual, grad_output, 1.0);

        let grad_attended = self
            .mixer
            .backward(&cache.mixer, &scaled(&grad_residual, scale))?;
        let mut grad_input = self.attention_norm.backward(&cache.input, &grad_attended);
        join(&mut grad_input, &grad_residual, 1.0);

        Ok(grad_input)
    }

    /// Every projection in the block that takes a LoRA adapter: all four
    /// attention projections and the feed-forward's, the MoE router aside.
    pub(crate) fn lora_linears_mut(&mut self) -> Vec<&mut Linear> {
        let mut linears = self.mixer.linears_mut();
        linears.extend(self.feed_forward.lora_linears_mut());
        linears
    }

    pub(crate) fn linears_mut(&mut self) -> Vec<&mut Linear> {
        let mut linears = self.mixer.linears_mut();
        linears.extend(self.feed_forward.linears_mut());
        linears
    }

    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        let mut params = self.attention_norm.params_mut();
        params.extend(self.mixer.params_mut());
        params.extend(self.feed_forward_norm.params_mut());
        params.extend(self.feed_forward.params_mut());
        params
    }

    pub fn num_parameters(&self) -> usize {
        self.attention_norm.weight.len()
            + self.mixer.num_parameters()
            + self.feed_forward_norm.weight.len()
            + self.feed_forward.num_parameters()
    }

    pub fn active_parameters(&self) -> usize {
        self.num_parameters() - self.feed_forward.num_parameters()
            + self.feed_forward.active_parameters()
    }
}

/// `branch = scale * branch + stream`: a residual add, the branch scaled.
fn join(branch: &mut Matrix, stream: &Matrix, scale: f32) {
    debug_assert_eq!(branch.data.len(), stream.data.len());
    // Two residual adds per block per pass over `[rows, d_model]`. Pure
    // streaming work, so it is worth spreading over the cores' memory ports.
    branch
        .data
        .par_chunks_mut(8192)
        .zip(stream.data.par_chunks(8192))
        .for_each(|(destination, source)| {
            for (slot, value) in destination.iter_mut().zip(source) {
                *slot = *slot * scale + value;
            }
        });
}

/// `scale * grad`, without a copy at the scale every block has outside warmup.
fn scaled(grad: &Matrix, scale: f32) -> Cow<'_, Matrix> {
    if scale == 1.0 {
        return Cow::Borrowed(grad);
    }
    let mut grad = grad.clone();
    grad.data.iter_mut().for_each(|value| *value *= scale);
    Cow::Owned(grad)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    fn block(feed_forward: impl FnOnce(&mut StdRng) -> FeedForward) -> TransformerBlock {
        let mut rng = StdRng::seed_from_u64(21);
        let rope = Rope::new(4, 32, 10000.0).unwrap();
        let ffn = feed_forward(&mut rng);
        TransformerBlock::new(8, 2, 1, 4, rope, ffn, 1e-6, &mut rng).unwrap()
    }

    fn inputs(tokens: usize) -> Matrix {
        Matrix::from_vec(
            tokens,
            8,
            (0..tokens * 8)
                .map(|i| ((i * 31) % 19) as f32 / 9.0 - 1.0)
                .collect(),
        )
    }

    #[test]
    fn a_dense_block_keeps_its_shape() {
        let layer = block(|rng| FeedForward::swiglu(8, 16, rng));
        let (output, _) = layer
            .forward_train(&inputs(4), Layout::default(), 0)
            .unwrap();

        assert_eq!((output.rows, output.cols), (4, 8));
    }

    #[test]
    fn a_moe_block_keeps_its_shape_and_reports_an_auxiliary_loss() {
        let layer = block(|rng| FeedForward::moe(8, MoeConfig::new(4, 2, 6), rng).unwrap());
        let (output, cache) = layer
            .forward_train(&inputs(5), Layout::default(), 0)
            .unwrap();

        assert_eq!((output.rows, output.cols), (5, 8));
        assert!(layer.feed_forward.is_moe());
        assert!(cache.auxiliary_loss() > 0.0);
    }

    #[test]
    fn a_dense_block_reports_no_auxiliary_loss() {
        let layer = block(|rng| FeedForward::swiglu(8, 16, rng));
        let (_, cache) = layer
            .forward_train(&inputs(3), Layout::default(), 0)
            .unwrap();

        assert_eq!(cache.auxiliary_loss(), 0.0);
    }

    #[test]
    fn a_cached_decode_reproduces_the_full_sequence_forward() {
        let layer = block(|rng| FeedForward::moe(8, MoeConfig::new(4, 2, 6), rng).unwrap());
        let sequence = inputs(5);
        let (expected, _) = layer
            .forward_train(&sequence, Layout::default(), 0)
            .unwrap();

        let mut cache = MixerState::Attention(crate::attention::KvCache::new(1, 4));
        for token in 0..sequence.rows {
            let step = Matrix::from_vec(1, 8, sequence.row(token).to_vec());
            let output = layer.forward_cached(&step, &mut cache, 0).unwrap();
            for (actual, expected) in output.data.iter().zip(expected.row(token)) {
                assert!((actual - expected).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn dense_block_backward_matches_finite_differences() {
        let mut layer = block(|rng| FeedForward::swiglu(8, 12, rng));
        let input = inputs(3);

        let (output, cache) = layer.forward_train(&input, Layout::default(), 0).unwrap();
        let grad_output = Matrix::from_vec(output.rows, output.cols, vec![1.0; output.data.len()]);
        let grad_input = layer.backward(&cache, &grad_output).unwrap();

        let epsilon = 1e-3;
        for index in 0..input.data.len() {
            let mut bumped = input.clone();
            bumped.data[index] += epsilon;
            let high: f32 = layer
                .forward_train(&bumped, Layout::default(), 0)
                .unwrap()
                .0
                .data
                .iter()
                .sum();
            bumped.data[index] -= 2.0 * epsilon;
            let low: f32 = layer
                .forward_train(&bumped, Layout::default(), 0)
                .unwrap()
                .0
                .data
                .iter()
                .sum();
            let numeric = (high - low) / (2.0 * epsilon);
            assert!(
                (grad_input.data[index] - numeric).abs() < 3e-2,
                "index {index}: {} vs {numeric}",
                grad_input.data[index]
            );
        }
    }

    #[test]
    fn moe_block_backward_matches_finite_differences() {
        let mut layer = block(|rng| {
            FeedForward::moe(
                8,
                MoeConfig::new(4, 2, 6)
                    .with_aux_loss_weight(0.0)
                    .with_router_z_loss_weight(0.0),
                rng,
            )
            .unwrap()
        });
        let input = inputs(3);

        let (output, cache) = layer.forward_train(&input, Layout::default(), 0).unwrap();
        let grad_output = Matrix::from_vec(output.rows, output.cols, vec![1.0; output.data.len()]);
        let grad_input = layer.backward(&cache, &grad_output).unwrap();

        let epsilon = 1e-3;
        for index in 0..input.data.len() {
            let mut bumped = input.clone();
            bumped.data[index] += epsilon;
            let high: f32 = layer
                .forward_train(&bumped, Layout::default(), 0)
                .unwrap()
                .0
                .data
                .iter()
                .sum();
            bumped.data[index] -= 2.0 * epsilon;
            let low: f32 = layer
                .forward_train(&bumped, Layout::default(), 0)
                .unwrap()
                .0
                .data
                .iter()
                .sum();
            let numeric = (high - low) / (2.0 * epsilon);
            assert!(
                (grad_input.data[index] - numeric).abs() < 3e-2,
                "index {index}: {} vs {numeric}",
                grad_input.data[index]
            );
        }
    }

    #[test]
    fn a_moe_block_has_more_total_than_active_parameters() {
        let layer = block(|rng| FeedForward::moe(8, MoeConfig::new(8, 2, 6), rng).unwrap());

        assert!(layer.num_parameters() > layer.active_parameters());
    }

    #[test]
    fn a_dense_block_has_no_inactive_parameters() {
        let layer = block(|rng| FeedForward::swiglu(8, 16, rng));

        assert_eq!(layer.num_parameters(), layer.active_parameters());
    }
}
