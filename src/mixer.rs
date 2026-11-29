//! The token mixer of a decoder block: the part that moves information
//! between positions. Attention today; MLA and Gated DeltaNet arrive in 6.0.

use crate::attention::{AttentionCache, KvCache, MultiHeadAttention};
use crate::batch::Layout;
use crate::matrix::Matrix;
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
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
#[non_exhaustive]
pub enum Mixer {
    Attention(MultiHeadAttention),
}

#[derive(Clone, Debug)]
pub(crate) enum MixerCache {
    Attention(AttentionCache),
}

/// What a decoding session keeps for one layer.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum MixerState {
    Attention(KvCache),
}

impl MixerState {
    /// Positions the state has seen.
    pub fn len(&self) -> usize {
        match self {
            Self::Attention(cache) => cache.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Keeps the first `positions` positions, as [`KvCache::truncate`] does.
    // ponytail: a recurrent state (Gated DeltaNet) cannot drop positions; it
    // will need a snapshot to roll back to, or a re-prefill. Decided in Phase 3.
    pub fn truncate(&mut self, positions: usize) {
        match self {
            Self::Attention(cache) => cache.truncate(positions),
        }
    }
}

impl Mixer {
    pub fn kind(&self) -> MixerKind {
        match self {
            Self::Attention(_) => MixerKind::Attention,
        }
    }

    pub fn d_model(&self) -> usize {
        match self {
            Self::Attention(attention) => attention.d_model(),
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
        }
    }

    pub(crate) fn linears_mut(&mut self) -> Vec<&mut Linear> {
        match self {
            Self::Attention(attention) => attention.linears_mut(),
        }
    }

    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        match self {
            Self::Attention(attention) => attention.params_mut(),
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
