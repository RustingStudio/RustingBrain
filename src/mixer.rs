//! The token mixer of a decoder block: the part that moves information
//! between positions. Attention today; MLA and Gated DeltaNet arrive in 6.0.

use crate::attention::{AttentionCache, KvCache, MultiHeadAttention};
use crate::batch::Layout;
use crate::gated_delta::{GatedDeltaCache, GatedDeltaNet, GatedDeltaState};
use crate::matrix::Matrix;
use crate::mla::{Mla, MlaCache, MlaKvCache};
use crate::network::NetworkError;
use crate::param::{Linear, Param};
use serde::{Deserialize, Serialize};

/// Which mixer a layer has, as `TransformerConfig::mixers` lists it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum MixerKind {
    Attention,
    Mla,
    GatedDelta,
}

/// Untagged, so a block's JSON holds the mixer's own fields, as 5.1 wrote
/// them. Variants must stay distinguishable by their required fields.
// One mixer per block, and blocks are few; boxing either variant would only
// add a pointer chase to the hot path.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
#[non_exhaustive]
pub enum Mixer {
    Attention(MultiHeadAttention),
    Mla(Mla),
    GatedDelta(GatedDeltaNet),
}

#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub(crate) enum MixerCache {
    Attention(AttentionCache),
    Mla(MlaCache),
    GatedDelta(GatedDeltaCache),
}

/// What a decoding session keeps for one layer.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum MixerState {
    Attention(KvCache),
    Mla(MlaKvCache),
    GatedDelta(GatedDeltaState),
}

impl MixerState {
    /// Positions the state has seen.
    pub fn len(&self) -> usize {
        match self {
            Self::Attention(cache) => cache.len(),
            Self::Mla(cache) => cache.len(),
            Self::GatedDelta(state) => state.len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether [`truncate`](Self::truncate) can keep any prefix, not only
    /// the whole state or none of it.
    /// Whether [`truncate`](Self::truncate) can cut to `positions` without
    /// a snapshot: false only for a window cache that already dropped
    /// positions the cut would need.
    pub fn can_truncate_to(&self, positions: usize) -> bool {
        !matches!(self, Self::Attention(cache) if !cache.can_truncate_to(positions))
    }

    /// Has a window cache keep `positions` more, as
    /// [`KvCache::set_slack`] does; other states keep every position.
    pub fn set_slack(&mut self, positions: usize) {
        if let Self::Attention(cache) = self {
            cache.set_slack(positions);
        }
    }

    pub fn can_truncate(&self) -> bool {
        // A windowed cache that dropped positions cannot get them back.
        matches!(self, Self::Attention(cache) if cache.dropped() == 0)
    }

    /// Keeps the first `positions` positions, as [`KvCache::truncate`] does.
    ///
    /// A Gated DeltaNet state cannot drop positions by itself. It keeps all
    /// of them, none at `positions == 0`, or goes back to a snapshot taken
    /// since `record_snapshots`. Any other length
    /// panics; check [`can_truncate`](Self::can_truncate) and re-prefill
    /// instead. Truncating ends the recording.
    pub fn truncate(&mut self, positions: usize) {
        match self {
            Self::Attention(cache) => cache.truncate(positions),
            Self::Mla(cache) => cache.truncate(positions),
            Self::GatedDelta(state) => {
                let snapshots = state.snapshots.take().unwrap_or_default();
                if positions >= state.len {
                } else if positions == 0 {
                    state.reset();
                } else if let Some((len, heads, conv_tail)) =
                    snapshots.into_iter().find(|(len, ..)| *len == positions)
                {
                    (state.len, state.heads, state.conv_tail) = (len, heads, conv_tail);
                } else {
                    panic!(
                        "a Gated DeltaNet state of {} positions cannot be cut to {positions}; \
                         truncate to 0 and re-prefill",
                        state.len
                    )
                }
            }
        }
    }

    /// Advances `rows` positions the token skipped (depth routing): no key, no
    /// recurrent state write, no convolution tail row.
    pub(crate) fn skip(&mut self, rows: usize) {
        match self {
            Self::Attention(cache) => cache.skip(rows),
            Self::Mla(cache) => cache.skip(rows),
            Self::GatedDelta(state) => {
                for _ in 0..rows {
                    state.len += 1;
                    if let Some(snapshots) = &mut state.snapshots {
                        snapshots.push((state.len, state.heads.clone(), state.conv_tail.clone()));
                    }
                }
            }
        }
    }

    /// Makes a Gated DeltaNet state keep a snapshot after each position it
    /// is fed from now on, until the next [`truncate`](Self::truncate).
    /// Other states can truncate anyway and ignore this.
    pub(crate) fn record_snapshots(&mut self) {
        if let Self::GatedDelta(state) = self {
            state.snapshots = Some(Vec::new());
        }
    }
}

impl Mixer {
    pub fn kind(&self) -> MixerKind {
        match self {
            Self::Attention(_) => MixerKind::Attention,
            Self::Mla(_) => MixerKind::Mla,
            Self::GatedDelta(_) => MixerKind::GatedDelta,
        }
    }

    pub fn d_model(&self) -> usize {
        match self {
            Self::Attention(attention) => attention.d_model(),
            Self::Mla(mla) => mla.d_model(),
            Self::GatedDelta(layer) => layer.d_model(),
        }
    }

    pub(crate) fn forward_train(
        &self,
        input: &Matrix,
        layout: Layout<'_>,
    ) -> Result<(Matrix, MixerCache), NetworkError> {
        match self {
            Self::Attention(attention) => {
                let (output, cache) = attention.forward_train(input, layout)?;
                Ok((output, MixerCache::Attention(cache)))
            }
            Self::Mla(mla) => {
                let (output, cache) = mla.forward_train(input, layout)?;
                Ok((output, MixerCache::Mla(cache)))
            }
            Self::GatedDelta(layer) => {
                let (output, cache) = layer.forward_train(input, layout)?;
                Ok((output, MixerCache::GatedDelta(cache)))
            }
        }
    }

    /// [`forward_train`](Self::forward_train) for the next chunk of each
    /// sequence, `states[s]` holding sequence `s`'s history and advancing
    /// over the chunk. No gradient reaches the history.
    pub(crate) fn forward_train_carried(
        &self,
        input: &Matrix,
        layout: Layout<'_>,
        states: &mut [&mut MixerState],
    ) -> Result<(Matrix, MixerCache), NetworkError> {
        let mismatch = || {
            NetworkError::InvalidConfig(format!(
                "a {:?} mixer got another mixer's carried state",
                self.kind()
            ))
        };
        match self {
            Self::Attention(attention) => {
                let mut caches = states
                    .iter_mut()
                    .map(|state| match &mut **state {
                        MixerState::Attention(cache) => Ok(cache),
                        _ => Err(mismatch()),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let (output, cache) =
                    attention.forward_train_carried(input, layout, &mut caches)?;
                Ok((output, MixerCache::Attention(cache)))
            }
            Self::Mla(mla) => {
                let mut caches = states
                    .iter_mut()
                    .map(|state| match &mut **state {
                        MixerState::Mla(cache) => Ok(cache),
                        _ => Err(mismatch()),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let (output, cache) = mla.forward_train_carried(input, layout, &mut caches)?;
                Ok((output, MixerCache::Mla(cache)))
            }
            Self::GatedDelta(layer) => {
                let mut caches = states
                    .iter_mut()
                    .map(|state| match &mut **state {
                        MixerState::GatedDelta(cache) => Ok(cache),
                        _ => Err(mismatch()),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let (output, cache) = layer.forward_train_carried(input, layout, &mut caches)?;
                Ok((output, MixerCache::GatedDelta(cache)))
            }
        }
    }

    pub(crate) fn backward(
        &mut self,
        cache: &MixerCache,
        grad_output: &Matrix,
    ) -> Result<Matrix, NetworkError> {
        match (self, cache) {
            (Self::Attention(attention), MixerCache::Attention(cache)) => {
                attention.backward(cache, grad_output)
            }
            (Self::Mla(mla), MixerCache::Mla(cache)) => mla.backward(cache, grad_output),
            (Self::GatedDelta(layer), MixerCache::GatedDelta(cache)) => {
                layer.backward(cache, grad_output)
            }
            (mixer, _) => Err(NetworkError::InvalidConfig(format!(
                "a {:?} mixer got another mixer's cache",
                mixer.kind()
            ))),
        }
    }

    pub fn forward_cached(
        &self,
        input: &Matrix,
        state: &mut MixerState,
    ) -> Result<Matrix, NetworkError> {
        match (self, state) {
            (Self::Attention(attention), MixerState::Attention(cache)) => {
                attention.forward_cached(input, cache)
            }
            (Self::Mla(mla), MixerState::Mla(cache)) => mla.forward_cached(input, cache),
            (Self::GatedDelta(layer), MixerState::GatedDelta(state)) => {
                layer.forward_cached(input, state)
            }
            (mixer, _) => Err(NetworkError::InvalidConfig(format!(
                "a {:?} mixer got another mixer's decoding state",
                mixer.kind()
            ))),
        }
    }

    /// The query projection, which every mixer has.
    pub fn query(&self) -> &Linear {
        match self {
            Self::Attention(attention) => &attention.query,
            Self::Mla(mla) => &mla.query,
            Self::GatedDelta(layer) => &layer.query,
        }
    }

    pub(crate) fn linears_mut(&mut self) -> Vec<&mut Linear> {
        match self {
            Self::Attention(attention) => attention.linears_mut(),
            Self::Mla(mla) => mla.linears_mut(),
            Self::GatedDelta(layer) => layer.linears_mut(),
        }
    }

    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        match self {
            Self::Attention(attention) => attention.params_mut(),
            Self::Mla(mla) => mla.params_mut(),
            Self::GatedDelta(layer) => layer.params_mut(),
        }
    }

    pub fn num_parameters(&self) -> usize {
        match self {
            Self::Attention(attention) => {
                attention.query.weight.len()
                    + attention.key.weight.len()
                    + attention.value.weight.len()
                    + attention.output.weight.len()
            }
            Self::Mla(mla) => mla.num_parameters(),
            Self::GatedDelta(layer) => layer.num_parameters(),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::transformer::TransformerLm;

    #[test]
    fn a_block_serializes_its_attention_the_way_5_1_did() {
        let model = TransformerLm::builder()
            .vocab_size(24)
            .d_model(16)
            .n_layers(1)
            .moe_layers([])
            .heads(4, 2, 4)
            .d_ff(32)
            .max_seq_len(32)
            .seed(1)
            .build()
            .unwrap();
        let json = serde_json::to_value(&model).unwrap();
        let block = &json["blocks"][0];
        // 5.1 wrote the attention struct itself under "attention", no tag.
        assert!(block["attention"]["query"].is_object(), "{block}");
        assert!(block.get("mixer").is_none());
        let restored: TransformerLm = serde_json::from_value(json).unwrap();
        assert_eq!(restored.blocks, model.blocks);
    }
}
