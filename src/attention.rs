//! Grouped-query self-attention with rotary positions and a causal mask.

use crate::activations::softmax;
use crate::batch::Layout;
use crate::matrix::Matrix;
use crate::network::NetworkError;
use crate::param::{Linear, Param};
use crate::rope::Rope;
use rand::rngs::StdRng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Growable key/value history for one attention layer.
///
/// Keys and values are stored post-RoPE and post-projection, laid out
/// `[entry, kv_heads * head_dim]`, so a decode step appends one row and the
/// attention math reads the whole buffer unchanged. Each entry keeps its
/// absolute position: a token that skipped the layer (depth routing) or was
/// padding has no entry, and the positions after it keep their place.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KvCache {
    keys: Vec<f32>,
    values: Vec<f32>,
    width: usize,
    length: usize,
    /// Positions dropped from the front by a windowed layer: no entry is
    /// below it.
    dropped: usize,
    /// The position of each entry, ascending.
    positions: Vec<usize>,
    /// The positions a window needs before the next query, from the last
    /// [`keep_last`](Self::keep_last).
    keep: usize,
    /// Positions kept past `keep`, so a cut of up to that many stays
    /// in the cache.
    slack: usize,
}

/// Rows a windowed prefill takes at a time: the cache holds at most the
/// window and one chunk.
const PREFILL_CHUNK: usize = 256;

#[cfg(test)]
thread_local! {
    /// The most entries any cache held since a test reset it.
    static PEAK_STORED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl KvCache {
    pub fn new(kv_heads: usize, head_dim: usize) -> Self {
        Self {
            width: kv_heads * head_dim,
            ..Self::default()
        }
    }

    /// Reserves room for `positions` tokens, so a generation loop does not
    /// reallocate on every step.
    pub fn with_capacity(kv_heads: usize, head_dim: usize, positions: usize) -> Self {
        let width = kv_heads * head_dim;
        Self {
            keys: Vec::with_capacity(width * positions),
            values: Vec::with_capacity(width * positions),
            width,
            positions: Vec::with_capacity(positions),
            ..Self::default()
        }
    }

    /// Number of cached positions, which is also the absolute position of the
    /// next token to be appended.
    pub fn len(&self) -> usize {
        self.length
    }

    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// Entries held: [`len`](Self::len) less the dropped and skipped
    /// positions.
    pub fn stored(&self) -> usize {
        self.positions.len()
    }

    /// The absolute position of each entry, ascending.
    pub fn positions(&self) -> &[usize] {
        &self.positions
    }

    /// Keeps the first `positions` positions and drops the rest, so a caller
    /// can take back tokens it fed, such as rejected speculative ones.
    ///
    /// Positions a windowed layer already dropped cannot come back: once it
    /// dropped any, a cut other than to zero or to the whole length panics.
    /// Check [`can_truncate_to`](Self::can_truncate_to) first.
    pub fn truncate(&mut self, positions: usize) {
        if positions == 0 {
            return self.clear();
        }
        assert!(
            self.can_truncate_to(positions),
            "a windowed KV cache dropped its first {} positions and cannot be cut to {positions}",
            self.dropped
        );
        self.length = self.length.min(positions);
        self.cut_entries(self.positions.partition_point(|&at| at < positions));
    }

    /// Keeps the first `entries` entries.
    fn cut_entries(&mut self, entries: usize) {
        self.positions.truncate(entries);
        self.keys.truncate(entries * self.width);
        self.values.truncate(entries * self.width);
    }

    /// Whether [`truncate`](Self::truncate) can cut to `positions`: zero,
    /// the whole length or more, or anything before the cache dropped a
    /// position. Once a window dropped any, the next query after a cut would
    /// need keys that are gone.
    pub fn can_truncate_to(&self, positions: usize) -> bool {
        positions == 0
            || self.dropped == 0
            || positions >= self.length
            || self.dropped + self.keep <= positions
    }

    /// Keeps `positions` more than the window needs, so that a cut of up to
    /// that many, such as a rejected speculative draft, stays in the cache.
    pub fn set_slack(&mut self, positions: usize) {
        self.slack = positions;
    }

    pub fn clear(&mut self) {
        self.keys.clear();
        self.values.clear();
        self.positions.clear();
        self.length = 0;
        self.dropped = 0;
    }

    /// Positions dropped from the front; no entry is below it.
    pub fn dropped(&self) -> usize {
        self.dropped
    }

    /// Drops every entry but those of the latest `positions` positions.
    // ponytail: shifts the buffer down each step, O(window) a token; a ring
    // buffer if decode with a long window shows up in a profile.
    fn keep_last(&mut self, positions: usize) {
        self.keep = positions;
        let cut = self.length.saturating_sub(positions + self.slack);
        if cut <= self.dropped {
            return;
        }
        self.dropped = cut;
        let excess = self.positions.partition_point(|&at| at < cut);
        self.keys.drain(..excess * self.width);
        self.values.drain(..excess * self.width);
        self.positions.drain(..excess);
    }

    /// Advances `rows` positions without entries: the tokens there skipped
    /// this layer (depth routing), so no later query reads them, while the
    /// positions after them keep their place.
    pub(crate) fn skip(&mut self, rows: usize) {
        self.length += rows;
    }

    /// Appends one or more positions worth of keys and values.
    pub fn append(&mut self, keys: &Matrix, values: &Matrix) -> Result<(), NetworkError> {
        self.append_valid(keys, values, &[])
    }

    /// [`append`](Self::append) of the rows of `keys` and `values` not in
    /// `invalid` (ascending, counted from the first row): the others take
    /// their positions without an entry.
    pub(crate) fn append_valid(
        &mut self,
        keys: &Matrix,
        values: &Matrix,
        invalid: &[usize],
    ) -> Result<(), NetworkError> {
        if keys.cols != self.width || values.cols != self.width {
            return Err(NetworkError::InvalidConfig(format!(
                "kv cache expected {} columns, got {} keys and {} values",
                self.width, keys.cols, values.cols
            )));
        }
        if invalid.is_empty() {
            self.keys.extend_from_slice(&keys.data);
            self.values.extend_from_slice(&values.data);
            self.positions.extend(self.length..self.length + keys.rows);
        } else {
            for row in (0..keys.rows).filter(|row| invalid.binary_search(row).is_err()) {
                self.keys.extend_from_slice(keys.row(row));
                self.values.extend_from_slice(values.row(row));
                self.positions.push(self.length + row);
            }
        }
        self.length += keys.rows;
        #[cfg(test)]
        PEAK_STORED.set(PEAK_STORED.get().max(self.positions.len()));
        Ok(())
    }

    /// Appends a carried chunk computed elsewhere (the device): the keys and
    /// values of its rows not in `invalid`, then drops what a `window` no
    /// longer reads, as [`MultiHeadAttention::forward_train_carried`] does.
    #[cfg(feature = "cuda")]
    pub(crate) fn append_chunk(
        &mut self,
        keys: &Matrix,
        values: &Matrix,
        invalid: &[usize],
        window: Option<usize>,
    ) -> Result<(), NetworkError> {
        self.append_valid(keys, values, invalid)?;
        if let Some(window) = window {
            self.keep_last(window - 1);
        }
        Ok(())
    }

    /// Keys of the entries, `[stored, kv_heads * head_dim]`.
    pub fn keys(&self) -> &[f32] {
        &self.keys
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }
}

/// Everything the backward pass needs from a training forward pass.
///
/// Attention backward needs the post-RoPE projections and the attention
/// probabilities, none of which can be recovered cheaply from the output. The
/// cached-decode path builds no cache at all, because generation never runs
/// backward.
#[derive(Clone, Debug)]
pub struct AttentionCache {
    input: Matrix,
    queries: Matrix,
    keys: Matrix,
    values: Matrix,
    /// `[head][row, key]`, one softmax row per query. A key column is an
    /// offset *within the query's own sequence*, so the matrix is
    /// `[batch * seq_len, seq_len]` however many sequences are packed in.
    probabilities: Vec<Matrix>,
    merged: Matrix,
    seq_len: usize,
    /// Set by [`MultiHeadAttention::forward_train_carried`], which leaves
    /// `keys`, `values` and `probabilities` empty: one entry per sequence.
    carried: Option<Vec<CarriedKeys>>,
}

/// One sequence of a carried chunk: the history it read, its cached keys and
/// values with the chunk's own last, and per head the weights over them.
#[derive(Clone, Debug)]
struct CarriedKeys {
    /// Absolute position of the chunk's first row.
    offset: usize,
    /// The chunk's rows that took an entry, in order.
    own: Vec<usize>,
    /// `[kv, kv_heads * head_dim]`, the entries of `own` the last.
    keys: Matrix,
    values: Matrix,
    /// `[head][seq_len, kv]`.
    probabilities: Vec<Matrix>,
}

/// Everything the backward pass needs from a cross-attention forward pass.
///
/// The same contents as [`AttentionCache`], except that the two token sets are
/// kept separately, because the backward pass has to hand a gradient back to
/// each of them. Both are needed even when the key side is a frozen encoder:
/// the projections still want their weight gradients.
#[derive(Clone, Debug)]
pub struct CrossAttentionCache {
    queries_in: Matrix,
    kv_in: Matrix,
    queries: Matrix,
    keys: Matrix,
    values: Matrix,
    /// `[head][queries, kv_len]`, one softmax row per query. Nothing is
    /// masked, so every row sums to one over the whole key set.
    probabilities: Vec<Matrix>,
    merged: Matrix,
    q_len: usize,
    kv_len: usize,
}

/// Multi-head attention with `num_kv_heads <= num_heads`.
///
/// Plain multi-head attention is the `num_kv_heads == num_heads` case, so there
/// is one implementation rather than two.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct MultiHeadAttention {
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub output: Linear,
    pub rope: Rope,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    /// Whether a query may only read keys at or before its own position.
    ///
    /// False is the encoder shape: every position reads the whole sequence.
    /// Defaults to true on load, so a snapshot written before this existed
    /// restores as the decoder it was.
    #[serde(default = "causal_by_default")]
    causal: bool,
    /// Whether rotary positions are applied to Q and K.
    ///
    /// False is the set shape: the rows are an unordered collection rather
    /// than a sequence, which is what a stack of learned latent queries is.
    /// Rotating them would impose an order the model then has to learn around.
    /// Defaults to true on load, for the same reason `causal` does.
    #[serde(default = "causal_by_default")]
    rope_enabled: bool,
    /// Sliding-window attention: a query at position `i` reads keys at
    /// `i - window + 1 ..= i` only. `None` reads the whole prefix.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    window: Option<usize>,
}

pub(crate) fn causal_by_default() -> bool {
    true
}

impl MultiHeadAttention {
    pub fn new(
        d_model: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rope: Rope,
        rng: &mut StdRng,
    ) -> Result<Self, NetworkError> {
        if num_heads == 0 || num_kv_heads == 0 {
            return Err(NetworkError::InvalidConfig(
                "attention needs at least one query head and one key/value head".into(),
            ));
        }
        if num_kv_heads > num_heads || !num_heads.is_multiple_of(num_kv_heads) {
            return Err(NetworkError::InvalidConfig(format!(
                "num_heads ({num_heads}) must be a multiple of num_kv_heads ({num_kv_heads})"
            )));
        }
        if rope.head_dim() != head_dim {
            return Err(NetworkError::InvalidConfig(format!(
                "rope was built for head_dim {} but attention uses {head_dim}",
                rope.head_dim()
            )));
        }

        Ok(Self {
            query: Linear::new(d_model, num_heads * head_dim, rng),
            key: Linear::new(d_model, num_kv_heads * head_dim, rng),
            value: Linear::new(d_model, num_kv_heads * head_dim, rng),
            output: Linear::new(num_heads * head_dim, d_model, rng),
            rope,
            num_heads,
            num_kv_heads,
            head_dim,
            causal: true,
            rope_enabled: true,
            window: None,
        })
    }

    /// Builds a cross-attention layer: queries come from one token set,
    /// keys and values from another, which may be a different width.
    ///
    /// `d_kv` is the width of the token set being read — 768 for a ViT-B
    /// tower feeding a narrower denoiser, say. The layer is non-causal and
    /// applies no rotary positions: the two sides have unrelated position
    /// systems, and whatever the key side's positions mean is already baked
    /// into the tokens by the encoder that produced them.
    ///
    /// `rope` is still required, because [`MultiHeadAttention`] carries one
    /// field for both shapes; clone the one the surrounding self-attention
    /// already built. Nothing reads it while `rope_enabled` is false.
    ///
    /// ```
    /// # use rusting_brain::{MultiHeadAttention, Rope};
    /// # use rand::SeedableRng;
    /// # let mut rng = rand::rngs::StdRng::seed_from_u64(0);
    /// let rope = Rope::new(8, 16, 10000.0)?;
    /// let layer = MultiHeadAttention::cross(64, 96, 4, 4, 8, rope, &mut rng)?;
    /// assert_eq!(layer.kv_features(), 96);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn cross(
        d_model: usize,
        d_kv: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rope: Rope,
        rng: &mut StdRng,
    ) -> Result<Self, NetworkError> {
        let mut layer = Self::new(d_model, num_heads, num_kv_heads, head_dim, rope, rng)?;
        layer.key = Linear::new(d_kv, num_kv_heads * head_dim, rng);
        layer.value = Linear::new(d_kv, num_kv_heads * head_dim, rng);
        layer.causal = false;
        layer.rope_enabled = false;
        Ok(layer)
    }

    /// Drops the causal mask, so every position reads the whole sequence.
    ///
    /// This is what separates an encoder from a decoder. Nothing else about
    /// the layer changes: the backward pass already treats a masked weight as
    /// a zero probability rather than as a special case, so it needs no
    /// knowledge of which shape it is differentiating.
    pub fn set_causal(&mut self, causal: bool) {
        self.causal = causal;
    }

    pub fn is_causal(&self) -> bool {
        self.causal
    }

    /// Turns rotary positions off, which is what a set of tokens with no
    /// order wants. See the `rope_enabled` field.
    pub fn set_rope_enabled(&mut self, enabled: bool) {
        self.rope_enabled = enabled;
    }

    pub fn is_rope_enabled(&self) -> bool {
        self.rope_enabled
    }

    /// Limits every query to the `window` latest keys, its own included. See
    /// the `window` field.
    pub fn set_window(&mut self, window: Option<usize>) {
        assert!(
            window.is_none() || self.causal,
            "a sliding window needs a causal layer"
        );
        assert_ne!(
            window,
            Some(0),
            "an attention window holds at least one key"
        );
        self.window = window;
    }

    pub fn window(&self) -> Option<usize> {
        self.window
    }

    /// The first key position a query at `position` reads.
    fn first_key(&self, position: usize) -> usize {
        self.window
            .map_or(0, |window| (position + 1).saturating_sub(window))
    }

    pub fn d_model(&self) -> usize {
        self.query.in_features()
    }

    /// Width of the token set the keys and values are read from. Equal to
    /// [`d_model`](Self::d_model) for self-attention.
    pub fn kv_features(&self) -> usize {
        self.key.in_features()
    }

    pub fn num_heads(&self) -> usize {
        self.num_heads
    }

    pub fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// How many query heads share one key/value head.
    fn group_size(&self) -> usize {
        self.num_heads / self.num_kv_heads
    }

    fn scale(&self) -> f32 {
        (self.head_dim as f32).sqrt().recip()
    }

    /// Full-sequence forward pass, keeping what the backward pass needs.
    ///
    /// `layout` says how the rows split into sequences; the default is one
    /// sequence covering every row. Attention is the only sub-layer where the
    /// split matters, because a token must not attend across a sequence
    /// boundary: a query at position `t` of its sequence sees keys `0..=t` of
    /// *that* sequence and nothing else.
    pub fn forward_train(
        &self,
        input: &Matrix,
        layout: Layout<'_>,
    ) -> Result<(Matrix, AttentionCache), NetworkError> {
        layout.check(input.rows)?;
        let seq_len = layout.seq_len(input.rows);
        let (queries, keys, values) = self.project_batched(input, seq_len)?;

        let mut probabilities = Vec::with_capacity(self.num_heads);
        let mut merged = Matrix::new(input.rows, self.num_heads * self.head_dim);

        for head in 0..self.num_heads {
            let scores = self.head_scores_batched(&queries, &keys, head, seq_len, layout.valid);
            self.accumulate_head_output_batched(&scores, &values, head, seq_len, &mut merged);
            probabilities.push(scores);
        }

        let output = self.output.forward(&merged);

        Ok((
            output,
            AttentionCache {
                input: input.clone(),
                queries,
                keys,
                values,
                probabilities,
                merged,
                seq_len,
                carried: None,
            },
        ))
    }

    /// [`forward_train`](Self::forward_train) for the next chunk of each
    /// sequence: `states[s]` holds sequence `s`'s history and takes the
    /// chunk's keys, as [`forward_cached`](Self::forward_cached) would. An
    /// invalid row is neither a query nor a key (a hole). The history is a
    /// constant: [`backward`](Self::backward) sends it no gradient.
    // ponytail: per-row loops over the history, not `sgemm`; the host is the
    // reference here, a device carry is what a long run wants.
    pub(crate) fn forward_train_carried(
        &self,
        input: &Matrix,
        layout: Layout<'_>,
        states: &mut [&mut KvCache],
    ) -> Result<(Matrix, AttentionCache), NetworkError> {
        layout.check(input.rows)?;
        let seq_len = layout.seq_len(input.rows);
        if !self.causal || states.len() * seq_len != input.rows {
            return Err(NetworkError::InvalidConfig(format!(
                "a carried chunk needs a causal layer and one state per sequence, got {} for {}",
                states.len(),
                input.rows / seq_len.max(1)
            )));
        }
        let width = self.num_kv_heads * self.head_dim;
        let mut queries = Matrix::new(input.rows, self.num_heads * self.head_dim);
        let mut merged = Matrix::new(input.rows, self.num_heads * self.head_dim);
        let mut carried = Vec::with_capacity(states.len());
        for (sequence, cache) in states.iter_mut().enumerate() {
            let start = sequence * seq_len;
            let rows = Matrix::from_vec(
                seq_len,
                input.cols,
                input.data[start * input.cols..(start + seq_len) * input.cols].to_vec(),
            );
            let offset = cache.len();
            let (part_queries, keys, values) = self.project(&rows, offset)?;
            let invalid: Vec<usize> = (0..seq_len)
                .filter(|&row| !layout.is_valid(start + row))
                .collect();
            cache.append_valid(&keys, &values, &invalid)?;
            let mut part = Matrix::new(seq_len, merged.cols);
            let mut probabilities = Vec::with_capacity(self.num_heads);
            for head in 0..self.num_heads {
                let mut scores = self.head_scores(
                    &part_queries,
                    cache.keys(),
                    width,
                    head,
                    offset,
                    cache.dropped(),
                    cache.positions(),
                )?;
                for &row in &invalid {
                    scores.row_mut(row).fill(0.0);
                }
                self.accumulate_head_output(&scores, cache.values(), width, head, &mut part);
                probabilities.push(scores);
            }
            let kv = cache.stored();
            carried.push(CarriedKeys {
                offset,
                own: (0..seq_len)
                    .filter(|row| invalid.binary_search(row).is_err())
                    .collect(),
                keys: Matrix::from_vec(kv, width, cache.keys().to_vec()),
                values: Matrix::from_vec(kv, width, cache.values().to_vec()),
                probabilities,
            });
            if let Some(window) = self.window {
                cache.keep_last(window - 1);
            }
            let span = start * merged.cols..(start + seq_len) * merged.cols;
            queries.data[span.clone()].copy_from_slice(&part_queries.data);
            merged.data[span].copy_from_slice(&part.data);
        }

        let output = self.output.forward(&merged);
        Ok((
            output,
            AttentionCache {
                input: input.clone(),
                queries,
                keys: Matrix::new(0, 0),
                values: Matrix::new(0, 0),
                probabilities: Vec::new(),
                merged,
                seq_len,
                carried: Some(carried),
            },
        ))
    }

    /// [`backward`](Self::backward) of [`forward_train_carried`](Self::forward_train_carried).
    fn backward_carried(
        &mut self,
        cache: &AttentionCache,
        carried: &[CarriedKeys],
        grad_output: &Matrix,
    ) -> Result<Matrix, NetworkError> {
        let (rows, seq_len, head_dim) = (cache.input.rows, cache.seq_len, self.head_dim);
        let scale = self.scale();
        let grad_merged = self.output.backward(&cache.merged, grad_output);
        let mut grad_queries = Matrix::new(rows, self.num_heads * head_dim);
        let mut grad_keys = Matrix::new(rows, self.num_kv_heads * head_dim);
        let mut grad_values = Matrix::new(rows, self.num_kv_heads * head_dim);
        for (sequence, part) in carried.iter().enumerate() {
            let start = sequence * seq_len;
            let kv = part.keys.rows;
            // History rows before the chunk's own: constants, no gradient.
            let history = kv - part.own.len();
            for head in 0..self.num_heads {
                let query_base = head * head_dim;
                let kv_base = (head / self.group_size()) * head_dim;
                for row in 0..seq_len {
                    let weights = part.probabilities[head].row(row);
                    let upstream = &grad_merged.row(start + row)[query_base..][..head_dim];
                    let mut grad_scores: Vec<f32> = (0..kv)
                        .map(|key| {
                            crate::matrix::dot(
                                upstream,
                                &part.values.row(key)[kv_base..][..head_dim],
                            )
                        })
                        .collect();
                    let mean = crate::matrix::dot(weights, &grad_scores);
                    for (slot, &weight) in grad_scores.iter_mut().zip(weights) {
                        *slot = weight * (*slot - mean) * scale;
                    }
                    let query = cache.queries.row(start + row)[query_base..][..head_dim].to_vec();
                    for (key, (&weight, &grad)) in weights.iter().zip(&grad_scores).enumerate() {
                        if weight == 0.0 {
                            continue;
                        }
                        let key_row = &part.keys.row(key)[kv_base..][..head_dim];
                        for (g, &k) in grad_queries.row_mut(start + row)[query_base..][..head_dim]
                            .iter_mut()
                            .zip(key_row)
                        {
                            *g += grad * k;
                        }
                        if key >= history {
                            let own = start + part.own[key - history];
                            for (g, &q) in grad_keys.row_mut(own)[kv_base..][..head_dim]
                                .iter_mut()
                                .zip(&query)
                            {
                                *g += grad * q;
                            }
                            for (g, &u) in grad_values.row_mut(own)[kv_base..][..head_dim]
                                .iter_mut()
                                .zip(upstream)
                            {
                                *g += weight * u;
                            }
                        }
                    }
                }
            }
        }
        if self.rope_enabled {
            let offsets: Vec<usize> = carried.iter().map(|part| part.offset).collect();
            self.rope
                .apply_at(&mut grad_queries, self.num_heads, &offsets, -1.0)?;
            self.rope
                .apply_at(&mut grad_keys, self.num_kv_heads, &offsets, -1.0)?;
        }
        let mut grad_input = self.query.backward(&cache.input, &grad_queries);
        let from_keys = self.key.backward(&cache.input, &grad_keys);
        let from_values = self.value.backward(&cache.input, &grad_values);
        for ((slot, k), v) in grad_input
            .data
            .iter_mut()
            .zip(&from_keys.data)
            .zip(&from_values.data)
        {
            *slot += k + v;
        }
        Ok(grad_input)
    }

    /// Incremental forward pass against a cache.
    ///
    /// `input` holds the new tokens only; the cache supplies the history. The
    /// first call with an empty cache and a full prompt is the prefill, every
    /// later call is normally a single row.
    pub fn forward_cached(
        &self,
        input: &Matrix,
        cache: &mut KvCache,
    ) -> Result<Matrix, NetworkError> {
        if !self.causal {
            return Err(NetworkError::InvalidConfig(
                "a bidirectional layer cannot decode from a cache: every position reads the \
                 whole sequence, so an appended token changes the tokens before it"
                    .into(),
            ));
        }
        if self.window.is_some() && input.rows > PREFILL_CHUNK {
            let cols = input.cols;
            let mut output = Vec::new();
            for rows in input.data.chunks(PREFILL_CHUNK * cols) {
                let part = Matrix::from_vec(rows.len() / cols, cols, rows.to_vec());
                output.extend(self.forward_cached(&part, cache)?.data);
            }
            return Ok(Matrix::from_vec(
                input.rows,
                output.len() / input.rows,
                output,
            ));
        }
        let position_offset = cache.len();
        let (queries, keys, values) = self.project(input, position_offset)?;
        cache.append(&keys, &values)?;

        let width = keys.cols;

        // The device kernel reads a whole dense history; a window or a
        // routed layer's gaps take the host math below.
        #[cfg(feature = "cuda")]
        if let Some(context) = self
            .gpu_context()
            .filter(|_| self.window.is_none() && cache.stored() == cache.len())
        {
            let history = cache.len();
            let cached_keys = Matrix::from_vec(history, width, cache.keys().to_vec());
            let cached_values = Matrix::from_vec(history, width, cache.values().to_vec());
            let (_, merged) = crate::gpu_transformer::attention_heads(
                &context,
                &queries,
                &cached_keys,
                &cached_values,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                position_offset,
                false,
            );
            return Ok(self.output.forward(&merged));
        }

        // The cache is read in place. Copying it into a `Matrix` per layer per
        // decoded token is O(history) memory traffic on top of O(history) math,
        // which dominates once the history is a few hundred tokens long.
        let mut merged = Matrix::new(input.rows, self.num_heads * self.head_dim);
        for head in 0..self.num_heads {
            let scores = self.head_scores(
                &queries,
                cache.keys(),
                width,
                head,
                position_offset,
                cache.dropped(),
                cache.positions(),
            )?;
            self.accumulate_head_output(&scores, cache.values(), width, head, &mut merged);
        }
        if let Some(window) = self.window {
            cache.keep_last(window - 1);
        }

        Ok(self.output.forward(&merged))
    }

    /// Accumulates weight gradients and returns `dL/dinput`.
    ///
    /// Training always sees the whole sequence at once, so this is the
    /// counterpart of [`MultiHeadAttention::forward_train`] only.
    pub fn backward(
        &mut self,
        cache: &AttentionCache,
        grad_output: &Matrix,
    ) -> Result<Matrix, NetworkError> {
        if let Some(carried) = &cache.carried {
            return self.backward_carried(cache, carried, grad_output);
        }
        let rows = cache.input.rows;
        let seq_len = cache.seq_len;
        let head_dim = self.head_dim;
        let scale = self.scale();
        let group_size = self.group_size();

        let grad_merged = self.output.backward(&cache.merged, grad_output);

        let mut grad_queries = Matrix::new(rows, self.num_heads * head_dim);
        let mut grad_keys = Matrix::new(rows, self.num_kv_heads * head_dim);
        let mut grad_values = Matrix::new(rows, self.num_kv_heads * head_dim);

        // One head of one sequence is a strided window of the packed
        // `[rows, heads * head_dim]` projections, and `sgemm` takes a row and a
        // column stride per operand, so each of the five products below reads
        // its head where it lies instead of gathering it into a temporary.
        // `dL/dscore` is the only scratch, and it is reused across heads.
        let sequences = rows / seq_len;
        let mut grad_scores = vec![0.0f32; seq_len * seq_len];

        for head in 0..self.num_heads {
            let probabilities = &cache.probabilities[head];
            let query_base = head * head_dim;
            let kv_base = (head / group_size) * head_dim;

            for sequence in 0..sequences {
                let probability_offset = sequence * seq_len * seq_len;
                let query_offset = sequence * seq_len * cache.queries.cols + query_base;
                let merged_offset = sequence * seq_len * grad_merged.cols + query_base;
                let key_offset = sequence * seq_len * cache.keys.cols + kv_base;
                let value_offset = sequence * seq_len * cache.values.cols + kv_base;

                unsafe {
                    // dL/dprobability = dL/dmerged_head * V_head^T.
                    matrixmultiply::sgemm(
                        seq_len,
                        head_dim,
                        seq_len,
                        1.0,
                        grad_merged.data.as_ptr().add(merged_offset),
                        grad_merged.cols as isize,
                        1,
                        cache.values.data.as_ptr().add(value_offset),
                        1,
                        cache.values.cols as isize,
                        0.0,
                        grad_scores.as_mut_ptr(),
                        seq_len as isize,
                        1,
                    );

                    // dL/dV_head += P^T * dL/dmerged_head. Accumulating rather
                    // than assigning is what makes grouped-query attention
                    // correct: `group_size` query heads share these columns.
                    matrixmultiply::sgemm(
                        seq_len,
                        seq_len,
                        head_dim,
                        1.0,
                        probabilities.data.as_ptr().add(probability_offset),
                        1,
                        seq_len as isize,
                        grad_merged.data.as_ptr().add(merged_offset),
                        grad_merged.cols as isize,
                        1,
                        1.0,
                        grad_values.data.as_mut_ptr().add(value_offset),
                        grad_values.cols as isize,
                        1,
                    );
                }

                // Softmax backward, in place over the whole square. A masked
                // entry has probability zero, so it stays zero here and the
                // causal mask needs no separate handling.
                for position in 0..seq_len {
                    let weights =
                        &probabilities.data[probability_offset + position * seq_len..][..seq_len];
                    let row = &mut grad_scores[position * seq_len..][..seq_len];
                    let dot: f32 = weights.iter().zip(row.iter()).map(|(p, g)| p * g).sum();
                    for (slot, &weight) in row.iter_mut().zip(weights) {
                        *slot = weight * (*slot - dot) * scale;
                    }
                }

                unsafe {
                    // dL/dQ_head += dL/dscore * K_head.
                    matrixmultiply::sgemm(
                        seq_len,
                        seq_len,
                        head_dim,
                        1.0,
                        grad_scores.as_ptr(),
                        seq_len as isize,
                        1,
                        cache.keys.data.as_ptr().add(key_offset),
                        cache.keys.cols as isize,
                        1,
                        1.0,
                        grad_queries.data.as_mut_ptr().add(query_offset),
                        grad_queries.cols as isize,
                        1,
                    );

                    // dL/dK_head += dL/dscore^T * Q_head, accumulating for the
                    // same grouped-query reason as the value gradient.
                    matrixmultiply::sgemm(
                        seq_len,
                        seq_len,
                        head_dim,
                        1.0,
                        grad_scores.as_ptr(),
                        1,
                        seq_len as isize,
                        cache.queries.data.as_ptr().add(query_offset),
                        cache.queries.cols as isize,
                        1,
                        1.0,
                        grad_keys.data.as_mut_ptr().add(key_offset),
                        grad_keys.cols as isize,
                        1,
                    );
                }
            }
        }

        // RoPE is orthogonal, so its backward pass is the same rotation
        // applied with the opposite sign.
        if self.rope_enabled {
            self.rope
                .apply_inverse_batched(&mut grad_queries, self.num_heads, seq_len)?;
            self.rope
                .apply_inverse_batched(&mut grad_keys, self.num_kv_heads, seq_len)?;
        }

        let mut grad_input = self.query.backward(&cache.input, &grad_queries);
        let from_keys = self.key.backward(&cache.input, &grad_keys);
        let from_values = self.value.backward(&cache.input, &grad_values);
        for ((slot, k), v) in grad_input
            .data
            .iter_mut()
            .zip(&from_keys.data)
            .zip(&from_values.data)
        {
            *slot += k + v;
        }

        Ok(grad_input)
    }

    /// Full forward pass reading one token set from another.
    ///
    /// `queries_in` is `[sequences * q_len, d_model]` and `kv_in` is
    /// `[sequences * kv_len, kv_features]`, and the two have to agree on how
    /// many sequences they hold. Query `i` of a sequence reads every key of
    /// *that* sequence and nothing from its neighbours.
    ///
    /// Neither the causal mask nor the rotary rotation applies here whatever
    /// [`set_causal`](Self::set_causal) and
    /// [`set_rope_enabled`](Self::set_rope_enabled) were told: a mask over two
    /// unrelated position systems has no meaning, and a query set that reads
    /// an encoder's output has no shared coordinate to rotate against.
    pub fn forward_train_cross(
        &self,
        queries_in: &Matrix,
        kv_in: &Matrix,
        q_len: usize,
        kv_len: usize,
    ) -> Result<(Matrix, CrossAttentionCache), NetworkError> {
        self.check_cross(queries_in, kv_in, q_len, kv_len)?;

        let queries = self.query.forward(queries_in);
        let keys = self.key.forward(kv_in);
        let values = self.value.forward(kv_in);

        let mut probabilities = Vec::with_capacity(self.num_heads);
        let mut merged = Matrix::new(queries_in.rows, self.num_heads * self.head_dim);

        for head in 0..self.num_heads {
            let scores = self.cross_head_scores(&queries, &keys, head, q_len, kv_len);
            self.accumulate_cross_head_output(&scores, &values, head, q_len, kv_len, &mut merged);
            probabilities.push(scores);
        }

        let output = self.output.forward(&merged);

        Ok((
            output,
            CrossAttentionCache {
                queries_in: queries_in.clone(),
                kv_in: kv_in.clone(),
                queries,
                keys,
                values,
                probabilities,
                merged,
                q_len,
                kv_len,
            },
        ))
    }

    /// Accumulates weight gradients and returns `(dL/dqueries_in, dL/dkv_in)`.
    ///
    /// The second gradient is what a caller drops when the key side is a
    /// frozen encoder, and what it propagates when the key side trains. The
    /// projections accumulate their own weight gradients either way.
    pub fn backward_cross(
        &mut self,
        cache: &CrossAttentionCache,
        grad_output: &Matrix,
    ) -> Result<(Matrix, Matrix), NetworkError> {
        let head_dim = self.head_dim;
        let scale = self.scale();
        let group_size = self.group_size();
        let q_len = cache.q_len;
        let kv_len = cache.kv_len;

        let grad_merged = self.output.backward(&cache.merged, grad_output);

        let mut grad_queries = Matrix::new(cache.queries.rows, self.num_heads * head_dim);
        let mut grad_keys = Matrix::new(cache.keys.rows, self.num_kv_heads * head_dim);
        let mut grad_values = Matrix::new(cache.values.rows, self.num_kv_heads * head_dim);

        // Laid out exactly like the self-attention backward above: a head is a
        // strided window of the packed projections, `sgemm` reads it where it
        // lies, and `grad_scores` is the only scratch. The one structural
        // difference is that the score block is `[q_len, kv_len]` rather than
        // square, so the two sides index with different lengths.
        let (query_cols, kv_cols) = (grad_queries.cols, grad_keys.cols);

        // One task per sequence, every head inside it: each sequence owns its
        // rows of the three gradients, so the tasks never write the same slot.
        grad_queries
            .data
            .par_chunks_mut(q_len * query_cols)
            .zip(grad_keys.data.par_chunks_mut(kv_len * kv_cols))
            .zip(grad_values.data.par_chunks_mut(kv_len * kv_cols))
            .enumerate()
            .for_each(|(sequence, ((grad_queries, grad_keys), grad_values))| {
                let mut grad_scores = vec![0.0f32; q_len * kv_len];
                for head in 0..self.num_heads {
                    let probabilities = &cache.probabilities[head];
                    let query_base = head * head_dim;
                    let kv_base = (head / group_size) * head_dim;
                    let probability_offset = sequence * q_len * kv_len;
                    let query_offset = sequence * q_len * cache.queries.cols + query_base;
                    let merged_offset = sequence * q_len * grad_merged.cols + query_base;
                    let key_offset = sequence * kv_len * cache.keys.cols + kv_base;
                    let value_offset = sequence * kv_len * cache.values.cols + kv_base;

                    unsafe {
                        // dL/dprobability = dL/dmerged_head * V_head^T.
                        matrixmultiply::sgemm(
                            q_len,
                            head_dim,
                            kv_len,
                            1.0,
                            grad_merged.data.as_ptr().add(merged_offset),
                            grad_merged.cols as isize,
                            1,
                            cache.values.data.as_ptr().add(value_offset),
                            1,
                            cache.values.cols as isize,
                            0.0,
                            grad_scores.as_mut_ptr(),
                            kv_len as isize,
                            1,
                        );

                        // dL/dV_head += P^T * dL/dmerged_head, accumulating
                        // because `group_size` query heads share these columns.
                        matrixmultiply::sgemm(
                            kv_len,
                            q_len,
                            head_dim,
                            1.0,
                            probabilities.data.as_ptr().add(probability_offset),
                            1,
                            kv_len as isize,
                            grad_merged.data.as_ptr().add(merged_offset),
                            grad_merged.cols as isize,
                            1,
                            1.0,
                            grad_values.as_mut_ptr().add(kv_base),
                            kv_cols as isize,
                            1,
                        );
                    }

                    // Softmax backward, in place. Nothing is masked here, so
                    // every entry of the block takes part.
                    for position in 0..q_len {
                        let weights =
                            &probabilities.data[probability_offset + position * kv_len..][..kv_len];
                        let row = &mut grad_scores[position * kv_len..][..kv_len];
                        let dot: f32 = weights.iter().zip(row.iter()).map(|(p, g)| p * g).sum();
                        for (slot, &weight) in row.iter_mut().zip(weights) {
                            *slot = weight * (*slot - dot) * scale;
                        }
                    }

                    unsafe {
                        // dL/dQ_head += dL/dscore * K_head.
                        matrixmultiply::sgemm(
                            q_len,
                            kv_len,
                            head_dim,
                            1.0,
                            grad_scores.as_ptr(),
                            kv_len as isize,
                            1,
                            cache.keys.data.as_ptr().add(key_offset),
                            cache.keys.cols as isize,
                            1,
                            1.0,
                            grad_queries.as_mut_ptr().add(query_base),
                            query_cols as isize,
                            1,
                        );

                        // dL/dK_head += dL/dscore^T * Q_head, accumulating for
                        // the same grouped-query reason as the value gradient.
                        matrixmultiply::sgemm(
                            kv_len,
                            q_len,
                            head_dim,
                            1.0,
                            grad_scores.as_ptr(),
                            1,
                            kv_len as isize,
                            cache.queries.data.as_ptr().add(query_offset),
                            cache.queries.cols as isize,
                            1,
                            1.0,
                            grad_keys.as_mut_ptr().add(kv_base),
                            kv_cols as isize,
                            1,
                        );
                    }
                }
            });

        // No inverse rotation: `forward_train_cross` applied none.
        let grad_queries_in = self.query.backward(&cache.queries_in, &grad_queries);

        let mut grad_kv_in = self.key.backward(&cache.kv_in, &grad_keys);
        let from_values = self.value.backward(&cache.kv_in, &grad_values);
        for (slot, value) in grad_kv_in.data.iter_mut().zip(&from_values.data) {
            *slot += value;
        }

        Ok((grad_queries_in, grad_kv_in))
    }

    /// Validates a cross-attention call and returns how many sequences it packs.
    fn check_cross(
        &self,
        queries_in: &Matrix,
        kv_in: &Matrix,
        q_len: usize,
        kv_len: usize,
    ) -> Result<usize, NetworkError> {
        if queries_in.cols != self.d_model() {
            return Err(NetworkError::InvalidInput {
                expected: self.d_model(),
                actual: queries_in.cols,
            });
        }
        if kv_in.cols != self.kv_features() {
            return Err(NetworkError::InvalidInput {
                expected: self.kv_features(),
                actual: kv_in.cols,
            });
        }
        if q_len == 0 || kv_len == 0 {
            return Err(NetworkError::InvalidConfig(
                "cross-attention needs at least one query and one key per sequence".into(),
            ));
        }
        if !queries_in.rows.is_multiple_of(q_len) || !kv_in.rows.is_multiple_of(kv_len) {
            return Err(NetworkError::InvalidConfig(format!(
                "{} query rows and {} key rows do not split into sequences of {q_len} and {kv_len}",
                queries_in.rows, kv_in.rows
            )));
        }
        let sequences = queries_in.rows / q_len;
        if sequences != kv_in.rows / kv_len {
            return Err(NetworkError::InvalidConfig(format!(
                "{sequences} query sequences against {} key sequences",
                kv_in.rows / kv_len
            )));
        }
        Ok(sequences)
    }

    /// Softmaxed cross-attention weights for one head, `[queries, kv_len]`.
    ///
    /// Nothing is masked, so every row is a full softmax over the key set of
    /// its own sequence.
    fn cross_head_scores(
        &self,
        queries: &Matrix,
        keys: &Matrix,
        head: usize,
        q_len: usize,
        kv_len: usize,
    ) -> Matrix {
        let head_dim = self.head_dim;
        let query_base = head * head_dim;
        let kv_base = (head / self.group_size()) * head_dim;
        let scale = self.scale();

        // One task per sequence. A caller that attends across a handful of
        // positions per pixel packs thousands of short sequences, and a
        // serial loop of tiny `sgemm` calls leaves every other core idle.
        let mut scores = Matrix::new(queries.rows, kv_len);
        scores
            .data
            .par_chunks_mut(q_len * kv_len)
            .enumerate()
            .for_each(|(sequence, block)| {
                let query_offset = sequence * q_len * queries.cols + query_base;
                let key_offset = sequence * kv_len * keys.cols + kv_base;
                unsafe {
                    matrixmultiply::sgemm(
                        q_len,
                        head_dim,
                        kv_len,
                        scale,
                        queries.data.as_ptr().add(query_offset),
                        queries.cols as isize,
                        1,
                        keys.data.as_ptr().add(key_offset),
                        1,
                        keys.cols as isize,
                        0.0,
                        block.as_mut_ptr(),
                        kv_len as isize,
                        1,
                    );
                }
            });

        scores.data.par_chunks_mut(kv_len).for_each(softmax);

        scores
    }

    /// `merged[:, head] += probabilities * V_head`, per sequence.
    fn accumulate_cross_head_output(
        &self,
        probabilities: &Matrix,
        values: &Matrix,
        head: usize,
        q_len: usize,
        kv_len: usize,
        merged: &mut Matrix,
    ) {
        let head_dim = self.head_dim;
        let query_base = head * head_dim;
        let kv_base = (head / self.group_size()) * head_dim;
        let cols = merged.cols;

        // A sequence's rows of `merged` are one contiguous block, so each task
        // owns the block it writes.
        merged
            .data
            .par_chunks_mut(q_len * cols)
            .enumerate()
            .for_each(|(sequence, block)| unsafe {
                matrixmultiply::sgemm(
                    q_len,
                    kv_len,
                    head_dim,
                    1.0,
                    probabilities.data.as_ptr().add(sequence * q_len * kv_len),
                    kv_len as isize,
                    1,
                    values
                        .data
                        .as_ptr()
                        .add(sequence * kv_len * values.cols + kv_base),
                    values.cols as isize,
                    1,
                    1.0,
                    block.as_mut_ptr().add(query_base),
                    cols as isize,
                    1,
                );
            });
    }

    /// Every projection in this layer, for uploading to a device or quantizing.
    pub(crate) fn linears_mut(&mut self) -> Vec<&mut Linear> {
        vec![
            &mut self.query,
            &mut self.key,
            &mut self.value,
            &mut self.output,
        ]
    }

    /// The device the projections live on, if any. Attention borrows it for the
    /// two score matmuls; everything between them stays on the host.
    #[cfg(feature = "cuda")]
    fn gpu_context(&self) -> Option<std::sync::Arc<crate::gpu_transformer::GpuContext>> {
        self.query
            .weight
            .device
            .as_ref()
            .map(|device| device.context().clone())
    }

    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        let mut params = self.query.params_mut();
        params.extend(self.key.params_mut());
        params.extend(self.value.params_mut());
        params.extend(self.output.params_mut());
        params
    }

    /// Q, K and V for the new tokens, with RoPE already applied to Q and K.
    fn project(
        &self,
        input: &Matrix,
        position_offset: usize,
    ) -> Result<(Matrix, Matrix, Matrix), NetworkError> {
        if input.cols != self.d_model() {
            return Err(NetworkError::InvalidInput {
                expected: self.d_model(),
                actual: input.cols,
            });
        }

        let mut queries = self.query.forward(input);
        let mut keys = self.key.forward(input);
        let values = self.value.forward(input);

        if self.rope_enabled {
            self.rope
                .apply(&mut queries, self.num_heads, position_offset)?;
            self.rope
                .apply(&mut keys, self.num_kv_heads, position_offset)?;
        }

        Ok((queries, keys, values))
    }

    /// Q, K and V for a packed batch, with RoPE already applied to Q and K.
    fn project_batched(
        &self,
        input: &Matrix,
        seq_len: usize,
    ) -> Result<(Matrix, Matrix, Matrix), NetworkError> {
        if input.cols != self.d_model() {
            return Err(NetworkError::InvalidInput {
                expected: self.d_model(),
                actual: input.cols,
            });
        }

        let mut queries = self.query.forward(input);
        let mut keys = self.key.forward(input);
        let values = self.value.forward(input);

        if self.rope_enabled {
            self.rope
                .apply_batched(&mut queries, self.num_heads, seq_len)?;
            self.rope
                .apply_batched(&mut keys, self.num_kv_heads, seq_len)?;
        }

        Ok((queries, keys, values))
    }

    /// Softmaxed attention weights for one head of a packed batch,
    /// `[batch * seq_len, seq_len]`.
    ///
    /// Column `k` of row `r` is the weight the query at position `r % seq_len`
    /// puts on key `k` *of its own sequence*. Masked entries are exactly zero
    /// rather than `-inf` exponentiated, so nothing downstream has to carry the
    /// mask around and no numerical accident can soften it.
    fn head_scores_batched(
        &self,
        queries: &Matrix,
        keys: &Matrix,
        head: usize,
        seq_len: usize,
        valid: Option<&[bool]>,
    ) -> Matrix {
        let head_dim = self.head_dim;
        let query_base = head * head_dim;
        let kv_base = (head / self.group_size()) * head_dim;
        let scale = self.scale();
        let sequences = queries.rows / seq_len;

        let mut scores = Matrix::new(queries.rows, seq_len);
        for sequence in 0..sequences {
            let query_offset = sequence * seq_len * queries.cols + query_base;
            let key_offset = sequence * seq_len * keys.cols + kv_base;
            let score_offset = sequence * seq_len * seq_len;

            // Q_head times K_head transposed, both read in place out of the
            // packed projections through `sgemm`'s row and column strides. The
            // masked upper triangle is computed and then discarded, which costs
            // half the multiplies but buys a single blocked, threaded kernel in
            // place of `seq_len` growing dot-product loops.
            unsafe {
                matrixmultiply::sgemm(
                    seq_len,
                    head_dim,
                    seq_len,
                    scale,
                    queries.data.as_ptr().add(query_offset),
                    queries.cols as isize,
                    1,
                    keys.data.as_ptr().add(key_offset),
                    1,
                    keys.cols as isize,
                    0.0,
                    scores.data.as_mut_ptr().add(score_offset),
                    seq_len as isize,
                    1,
                );
            }
        }

        // Normalizing afterwards rather than inside the loop above puts every
        // row of every sequence in one parallel pass. `softmax` is an `exp` per
        // element, and the masked tail is cleared to an exact zero so that
        // nothing downstream has to know where the causal boundary is.
        scores
            .data
            .par_chunks_mut(seq_len)
            .enumerate()
            .for_each(|(row, weights)| {
                let position = row % seq_len;
                let is_valid = |row: usize| valid.is_none_or(|valid| valid[row]);
                // An invalid row is no query: its weights, and so its output,
                // are zero.
                if !is_valid(row) {
                    weights.fill(0.0);
                    return;
                }
                let visible = if self.causal { position + 1 } else { seq_len };
                let first = self.first_key(position);
                // An invalid row is no key either. A valid query always reads
                // itself, so the row keeps a finite maximum.
                if valid.is_some() {
                    let start = row - position;
                    for (key, weight) in weights.iter_mut().enumerate().take(visible).skip(first) {
                        if !is_valid(start + key) {
                            *weight = f32::NEG_INFINITY;
                        }
                    }
                }
                softmax(&mut weights[first..visible]);
                weights[..first].fill(0.0);
                weights[visible..].fill(0.0);
            });

        scores
    }

    /// `merged[:, head] += probabilities * V_head`, per sequence.
    fn accumulate_head_output_batched(
        &self,
        probabilities: &Matrix,
        values: &Matrix,
        head: usize,
        seq_len: usize,
        merged: &mut Matrix,
    ) {
        let head_dim = self.head_dim;
        let query_base = head * head_dim;
        let kv_base = (head / self.group_size()) * head_dim;
        let sequences = probabilities.rows / seq_len;

        for sequence in 0..sequences {
            // Masked weights are exactly zero, so the whole square takes part
            // in the multiply and the causal mask costs nothing here. `beta` is
            // one because the head writes its own column range of `merged`.
            unsafe {
                matrixmultiply::sgemm(
                    seq_len,
                    seq_len,
                    head_dim,
                    1.0,
                    probabilities
                        .data
                        .as_ptr()
                        .add(sequence * seq_len * seq_len),
                    seq_len as isize,
                    1,
                    values
                        .data
                        .as_ptr()
                        .add(sequence * seq_len * values.cols + kv_base),
                    values.cols as isize,
                    1,
                    1.0,
                    merged
                        .data
                        .as_mut_ptr()
                        .add(sequence * seq_len * merged.cols + query_base),
                    merged.cols as isize,
                    1,
                );
            }
        }
    }

    /// Softmaxed attention weights for one head, `[queries, entries]`.
    ///
    /// Row `i` describes the query at absolute position
    /// `position_offset + i`, which may attend to every entry from its
    /// window's first position up to and including its own; `positions`
    /// holds each entry's. Masked entries are left at zero rather than set
    /// to `-inf` and exponentiated, so the causal structure is in the loop
    /// bounds and cannot be softened by a numerical accident.
    #[allow(clippy::too_many_arguments)]
    fn head_scores(
        &self,
        queries: &Matrix,
        keys: &[f32],
        key_cols: usize,
        head: usize,
        position_offset: usize,
        dropped: usize,
        positions: &[usize],
    ) -> Result<Matrix, NetworkError> {
        let head_dim = self.head_dim;
        let query_base = head * head_dim;
        let kv_base = (head / self.group_size()) * head_dim;
        let scale = self.scale();

        let mut scores = Matrix::new(queries.rows, positions.len());
        for query in 0..queries.rows {
            let query_row = &queries.row(query)[query_base..query_base + head_dim];
            let position = position_offset + query;
            let first = self.first_key(position);
            if first < dropped {
                return Err(NetworkError::InvalidConfig(format!(
                    "a query at position {position} needs keys its window cache dropped \
                     (the first {dropped})"
                )));
            }
            let first = positions.partition_point(|&at| at < first);
            let visible = positions.partition_point(|&at| at <= position);

            let row = scores.row_mut(query);
            for (key, slot) in row.iter_mut().enumerate().take(visible).skip(first) {
                let base = key * key_cols + kv_base;
                let key_row = &keys[base..base + head_dim];
                *slot = crate::matrix::dot(query_row, key_row) * scale;
            }
            softmax(&mut row[first..visible]);
        }

        Ok(scores)
    }

    /// `merged[:, head] += probabilities * V_head`.
    fn accumulate_head_output(
        &self,
        probabilities: &Matrix,
        values: &[f32],
        value_cols: usize,
        head: usize,
        merged: &mut Matrix,
    ) {
        let head_dim = self.head_dim;
        let query_base = head * head_dim;
        let kv_base = (head / self.group_size()) * head_dim;

        for query in 0..probabilities.rows {
            let weights = probabilities.row(query);
            let target = &mut merged.row_mut(query)[query_base..query_base + head_dim];

            for (key, &weight) in weights.iter().enumerate() {
                if weight == 0.0 {
                    continue;
                }
                let base = key * value_cols + kv_base;
                let value_row = &values[base..base + head_dim];
                for (slot, &value) in target.iter_mut().zip(value_row) {
                    *slot += weight * value;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    fn attention(num_heads: usize, num_kv_heads: usize) -> MultiHeadAttention {
        let mut rng = StdRng::seed_from_u64(11);
        let head_dim = 4;
        let rope = Rope::new(head_dim, 32, 10000.0).unwrap();
        MultiHeadAttention::new(8, num_heads, num_kv_heads, head_dim, rope, &mut rng).unwrap()
    }

    fn inputs(tokens: usize, d_model: usize) -> Matrix {
        // Deterministic, spread over both signs, and not symmetric in a way
        // that could hide an indexing mistake.
        Matrix::from_vec(
            tokens,
            d_model,
            (0..tokens * d_model)
                .map(|i| ((i * 37) % 23) as f32 / 11.0 - 1.0)
                .collect(),
        )
    }

    #[test]
    fn output_keeps_the_model_dimension() {
        let layer = attention(2, 2);
        let (output, _) = layer
            .forward_train(&inputs(5, 8), Layout::default())
            .unwrap();

        assert_eq!(output.rows, 5);
        assert_eq!(output.cols, 8);
    }

    #[test]
    fn grouped_query_heads_must_divide_evenly() {
        let mut rng = StdRng::seed_from_u64(1);
        let rope = Rope::new(4, 32, 10000.0).unwrap();

        assert!(MultiHeadAttention::new(8, 6, 4, 4, rope.clone(), &mut rng).is_err());
        assert!(MultiHeadAttention::new(8, 4, 8, 4, rope, &mut rng).is_err());
    }

    #[test]
    fn attention_weights_sum_to_one_over_the_visible_prefix() {
        let layer = attention(2, 1);
        let (_, cache) = layer
            .forward_train(&inputs(4, 8), Layout::default())
            .unwrap();

        for head in &cache.probabilities {
            for query in 0..head.rows {
                let total: f32 = head.row(query).iter().sum();
                assert!((total - 1.0).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn the_causal_mask_zeroes_every_future_key() {
        let layer = attention(2, 2);
        let (_, cache) = layer
            .forward_train(&inputs(5, 8), Layout::default())
            .unwrap();

        for head in &cache.probabilities {
            for query in 0..head.rows {
                for key in (query + 1)..head.cols {
                    assert_eq!(head.row(query)[key], 0.0, "query {query} saw key {key}");
                }
            }
        }
    }

    #[test]
    fn a_later_token_cannot_change_an_earlier_output() {
        let layer = attention(2, 1);
        let original = inputs(4, 8);
        let (before, _) = layer.forward_train(&original, Layout::default()).unwrap();

        // Rewrite the last token entirely. Everything before it must be
        // bit-for-bit unchanged, which is the property the mask exists for.
        let mut edited = original.clone();
        for value in edited.row_mut(3) {
            *value = 9.0;
        }
        let (after, _) = layer.forward_train(&edited, Layout::default()).unwrap();

        assert_eq!(&before.data[..3 * 8], &after.data[..3 * 8]);
        assert_ne!(before.row(3), after.row(3));
    }

    #[test]
    fn a_bidirectional_layer_lets_a_later_token_change_an_earlier_output() {
        let mut layer = attention(2, 1);
        layer.set_causal(false);
        let original = inputs(4, 8);
        let (before, _) = layer.forward_train(&original, Layout::default()).unwrap();

        let mut edited = original.clone();
        for value in edited.row_mut(3) {
            *value = 9.0;
        }
        let (after, _) = layer.forward_train(&edited, Layout::default()).unwrap();

        // The exact opposite of the causal case: every earlier position reads
        // the token that changed, so every output moves.
        for token in 0..4 {
            assert_ne!(before.row(token), after.row(token), "token {token}");
        }
    }

    #[test]
    fn a_bidirectional_layer_refuses_to_decode_from_a_cache() {
        let mut layer = attention(2, 1);
        layer.set_causal(false);
        let mut cache = KvCache::new(1, 4);

        assert!(layer.forward_cached(&inputs(1, 8), &mut cache).is_err());
    }

    #[test]
    fn bidirectional_backward_matches_finite_differences() {
        let mut layer = attention(2, 1);
        layer.set_causal(false);
        let input = inputs(4, 8);

        let (output, cache) = layer.forward_train(&input, Layout::default()).unwrap();
        let grad_output = Matrix::from_vec(output.rows, output.cols, vec![1.0; output.data.len()]);
        let grad_input = layer.backward(&cache, &grad_output).unwrap();

        let epsilon = 1e-3;
        for index in 0..input.data.len() {
            let mut bumped = input.clone();
            bumped.data[index] += epsilon;
            let high: f32 = layer
                .forward_train(&bumped, Layout::default())
                .unwrap()
                .0
                .data
                .iter()
                .sum();
            bumped.data[index] -= 2.0 * epsilon;
            let low: f32 = layer
                .forward_train(&bumped, Layout::default())
                .unwrap()
                .0
                .data
                .iter()
                .sum();
            let numeric = (high - low) / (2.0 * epsilon);
            assert!(
                (grad_input.data[index] - numeric).abs() < 2e-2,
                "index {index}: {} vs {numeric}",
                grad_input.data[index]
            );
        }
    }

    #[test]
    fn a_cached_decode_reproduces_the_full_sequence_forward() {
        let layer = attention(4, 2);
        let sequence = inputs(6, 8);
        let (expected, _) = layer.forward_train(&sequence, Layout::default()).unwrap();

        let mut cache = KvCache::new(2, 4);
        for token in 0..sequence.rows {
            let step = Matrix::from_vec(1, 8, sequence.row(token).to_vec());
            let output = layer.forward_cached(&step, &mut cache).unwrap();

            assert_eq!(cache.len(), token + 1);
            for (actual, expected) in output.data.iter().zip(expected.row(token)) {
                assert!(
                    (actual - expected).abs() < 1e-5,
                    "token {token}: {actual} vs {expected}"
                );
            }
        }
    }

    fn windowed(window: usize) -> MultiHeadAttention {
        let mut layer = attention(4, 2);
        layer.set_window(Some(window));
        layer
    }

    #[test]
    #[should_panic(expected = "cannot be cut")]
    fn a_window_cache_that_dropped_positions_refuses_a_cut_into_its_history() {
        // Window 3, five fed then two: seven positions, the last two kept.
        let attention = windowed(3);
        let mut cache = KvCache::new(2, 4);
        for rows in [5, 2] {
            let input = Matrix::from_vec(rows, 8, (0..rows * 8).map(|i| i as f32 * 0.1).collect());
            attention.forward_cached(&input, &mut cache).unwrap();
        }
        assert!(cache.dropped() > 0);
        assert!(!cache.can_truncate_to(6) && cache.can_truncate_to(7) && cache.can_truncate_to(0));
        cache.truncate(6);
    }

    /// A cache trimmed for window 3 handed to a window-5 layer: the query
    /// needs keys that are gone, which is an error, not a panic.
    #[test]
    fn a_wider_window_on_a_trimmed_cache_is_an_error() {
        let mut cache = KvCache::new(2, 4);
        let input = |rows: usize| Matrix::from_vec(rows, 8, vec![0.1; rows * 8]);
        windowed(3).forward_cached(&input(5), &mut cache).unwrap();
        assert!(cache.dropped() > 0);
        let error = windowed(5)
            .forward_cached(&input(1), &mut cache)
            .unwrap_err();
        assert!(error.to_string().contains("dropped"), "{error}");
    }

    #[test]
    #[should_panic(expected = "causal")]
    fn a_bidirectional_layer_takes_no_window() {
        let mut attention = attention(4, 2);
        attention.set_causal(false);
        attention.set_window(Some(2));
    }

    #[test]
    fn a_window_as_long_as_the_sequence_is_plain_attention() {
        let plain = attention(4, 2);
        let layer = windowed(6);
        // Two sequences of 6, so the window also has to respect the boundary.
        let input = inputs(12, 8);
        let layout = Layout {
            seq_len: Some(6),
            valid: None,
        };
        let (expected, _) = plain.forward_train(&input, layout).unwrap();
        let (actual, _) = layer.forward_train(&input, layout).unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn a_token_outside_the_window_changes_nothing() {
        let layer = windowed(3);
        let input = inputs(6, 8);
        let mut changed = input.clone();
        changed.row_mut(0).iter_mut().for_each(|x| *x += 0.5);

        let (before, cache) = layer.forward_train(&input, Layout::default()).unwrap();
        let (after, _) = layer.forward_train(&changed, Layout::default()).unwrap();
        // Position 2 still reads position 0; position 3 on is past it.
        assert_ne!(before.row(2), after.row(2));
        for row in 3..6 {
            assert_eq!(before.row(row), after.row(row), "row {row}");
        }
        for head in &cache.probabilities {
            for query in 0..6 {
                for key in 0..6 {
                    let inside = key <= query && query - key < 3;
                    assert_eq!(head.row(query)[key] > 0.0, inside, "{query} {key}");
                }
            }
        }
    }

    #[test]
    fn an_invalid_row_is_not_a_key() {
        let layer = attention(4, 2);
        let input = inputs(5, 8);
        let mut changed = input.clone();
        changed.row_mut(2).iter_mut().for_each(|x| *x -= 0.7);
        let valid = [true, true, false, true, true];
        let layout = Layout {
            seq_len: None,
            valid: Some(&valid),
        };

        let (before, cache) = layer.forward_train(&input, layout).unwrap();
        let (after, _) = layer.forward_train(&changed, layout).unwrap();
        assert!(before.row(2).iter().all(|&x| x == 0.0));
        assert_eq!(before, after);
        for head in &cache.probabilities {
            for query in 0..5 {
                assert_eq!(head.row(query)[2], 0.0, "query {query}");
            }
        }

        // Nothing flows back into the invalid row either.
        let mut layer = layer;
        let grad = inputs(5, 8);
        let grad_input = layer.backward(&cache, &grad).unwrap();
        assert!(grad_input.row(2).iter().all(|&x| x == 0.0));
    }

    #[test]
    fn cached_window_attention_matches_the_batch_forward() {
        let layer = windowed(3);
        let sequence = inputs(9, 8);
        let (expected, _) = layer.forward_train(&sequence, Layout::default()).unwrap();

        // A prompt longer than the window, then one token at a time.
        let mut cache = KvCache::new(2, 4);
        let prompt = Matrix::from_vec(5, 8, sequence.data[..5 * 8].to_vec());
        let output = layer.forward_cached(&prompt, &mut cache).unwrap();
        let mut outputs = output.data;
        assert!(cache.keys().len() <= 2 * cache.width);
        for token in 5..sequence.rows {
            let step = Matrix::from_vec(1, 8, sequence.row(token).to_vec());
            outputs.extend(layer.forward_cached(&step, &mut cache).unwrap().data);
            assert_eq!(cache.len(), token + 1);
            assert!(cache.keys().len() <= 2 * cache.width);
            assert!(cache.values().len() <= 2 * cache.width);
        }
        for (i, (actual, expected)) in outputs.iter().zip(&expected.data).enumerate() {
            assert!(
                (actual - expected).abs() < 1e-5,
                "{i}: {actual} vs {expected}"
            );
        }
    }

    /// A windowed prompt goes in chunks: the cache never holds more than
    /// the window and one chunk, and the output is the batch forward's.
    #[test]
    fn a_long_windowed_prompt_prefills_in_chunks() {
        let rope = Rope::new(4, 1024, 10000.0).unwrap();
        let mut rng = StdRng::seed_from_u64(11);
        let mut layer = MultiHeadAttention::new(8, 4, 2, 4, rope, &mut rng).unwrap();
        layer.set_window(Some(3));
        let sequence = inputs(600, 8);
        let (expected, _) = layer.forward_train(&sequence, Layout::default()).unwrap();
        let mut cache = KvCache::new(2, 4);
        PEAK_STORED.set(0);
        let output = layer.forward_cached(&sequence, &mut cache).unwrap();
        assert!(
            PEAK_STORED.get() <= 2 + PREFILL_CHUNK,
            "held {} entries",
            PEAK_STORED.get()
        );
        for (i, (actual, expected)) in output.data.iter().zip(&expected.data).enumerate() {
            assert!(
                (actual - expected).abs() < 1e-5,
                "{i}: {actual} vs {expected}"
            );
        }
    }

    #[test]
    fn a_prefill_then_decode_reproduces_the_full_sequence_forward() {
        let layer = attention(2, 2);
        let sequence = inputs(5, 8);
        let (expected, _) = layer.forward_train(&sequence, Layout::default()).unwrap();

        let mut cache = KvCache::new(2, 4);
        let prompt = Matrix::from_vec(3, 8, sequence.data[..3 * 8].to_vec());
        layer.forward_cached(&prompt, &mut cache).unwrap();

        for token in 3..sequence.rows {
            let step = Matrix::from_vec(1, 8, sequence.row(token).to_vec());
            let output = layer.forward_cached(&step, &mut cache).unwrap();
            for (actual, expected) in output.data.iter().zip(expected.row(token)) {
                assert!((actual - expected).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn backward_matches_finite_differences() {
        let mut layer = attention(2, 1);
        let input = inputs(4, 8);

        let (output, cache) = layer.forward_train(&input, Layout::default()).unwrap();
        let grad_output = Matrix::from_vec(output.rows, output.cols, vec![1.0; output.data.len()]);
        let grad_input = layer.backward(&cache, &grad_output).unwrap();

        let epsilon = 1e-3;
        for index in 0..input.data.len() {
            let mut bumped = input.clone();
            bumped.data[index] += epsilon;
            let high: f32 = layer
                .forward_train(&bumped, Layout::default())
                .unwrap()
                .0
                .data
                .iter()
                .sum();
            bumped.data[index] -= 2.0 * epsilon;
            let low: f32 = layer
                .forward_train(&bumped, Layout::default())
                .unwrap()
                .0
                .data
                .iter()
                .sum();
            let numeric = (high - low) / (2.0 * epsilon);
            assert!(
                (grad_input.data[index] - numeric).abs() < 2e-2,
                "index {index}: {} vs {numeric}",
                grad_input.data[index]
            );
        }
    }

    #[test]
    fn query_weight_gradient_matches_finite_differences() {
        let mut layer = attention(2, 2);
        let input = inputs(3, 8);

        let (output, cache) = layer.forward_train(&input, Layout::default()).unwrap();
        let grad_output = Matrix::from_vec(output.rows, output.cols, vec![1.0; output.data.len()]);
        layer.backward(&cache, &grad_output).unwrap();
        let analytic = layer.query.weight.grad.data.clone();

        let epsilon = 1e-3;
        for (index, &expected) in analytic.iter().enumerate() {
            let mut probe = layer.clone();
            probe.query.weight.value.data[index] += epsilon;
            let high: f32 = probe
                .forward_train(&input, Layout::default())
                .unwrap()
                .0
                .data
                .iter()
                .sum();
            probe.query.weight.value.data[index] -= 2.0 * epsilon;
            let low: f32 = probe
                .forward_train(&input, Layout::default())
                .unwrap()
                .0
                .data
                .iter()
                .sum();
            let numeric = (high - low) / (2.0 * epsilon);
            assert!(
                (expected - numeric).abs() < 2e-2,
                "index {index}: {} vs {numeric}",
                expected
            );
        }
    }

    #[test]
    fn a_cache_rejects_the_wrong_width() {
        let mut cache = KvCache::new(2, 4);
        assert!(
            cache
                .append(&Matrix::new(1, 4), &Matrix::new(1, 4))
                .is_err()
        );
    }

    // --- cross-attention ---------------------------------------------------

    fn cross(num_heads: usize, num_kv_heads: usize) -> MultiHeadAttention {
        let mut rng = StdRng::seed_from_u64(7);
        let head_dim = 4;
        let rope = Rope::new(head_dim, 32, 10000.0).unwrap();
        // d_model 8, key/value side 6: the widths must be allowed to differ.
        MultiHeadAttention::cross(8, 6, num_heads, num_kv_heads, head_dim, rope, &mut rng).unwrap()
    }

    /// A scalar to differentiate: the sum of the output weighted by a fixed,
    /// non-uniform pattern, so no gradient can cancel itself out of the total.
    fn weights(rows: usize, cols: usize) -> Matrix {
        Matrix::from_vec(
            rows,
            cols,
            (0..rows * cols)
                .map(|i| ((i * 13) % 17) as f32 / 8.0 - 1.0)
                .collect(),
        )
    }

    fn objective(output: &Matrix, weight: &Matrix) -> f32 {
        output
            .data
            .iter()
            .zip(&weight.data)
            .map(|(value, weight)| value * weight)
            .sum()
    }

    #[test]
    fn cross_output_keeps_the_query_shape() {
        let layer = cross(2, 2);
        let (output, cache) = layer
            .forward_train_cross(&inputs(6, 8), &inputs(4, 6), 3, 2)
            .unwrap();

        assert_eq!(output.rows, 6);
        assert_eq!(output.cols, 8);
        assert_eq!(cache.probabilities[0].rows, 6);
        assert_eq!(cache.probabilities[0].cols, 2);
    }

    #[test]
    fn cross_attends_to_every_key_of_its_own_sequence_only() {
        let layer = cross(2, 1);
        let (_, cache) = layer
            .forward_train_cross(&inputs(4, 8), &inputs(6, 6), 2, 3)
            .unwrap();

        // Two sequences of two queries, each reading three keys, and every row
        // is a full softmax: no mask, so nothing is zero and each row sums to
        // one over its own three keys.
        for head in &cache.probabilities {
            for row in 0..head.rows {
                let total: f32 = head.row(row).iter().sum();
                assert!((total - 1.0).abs() < 1e-5, "row {row} sums to {total}");
                assert!(head.row(row).iter().all(|&weight| weight > 0.0));
            }
        }
    }

    #[test]
    fn cross_rejects_mismatched_sequence_counts() {
        let layer = cross(2, 2);
        // Two query sequences of two against three key sequences of two.
        assert!(
            layer
                .forward_train_cross(&inputs(4, 8), &inputs(6, 6), 2, 2)
                .is_err()
        );
    }

    #[test]
    fn cross_rejects_the_wrong_key_width() {
        let layer = cross(2, 2);
        assert!(
            layer
                .forward_train_cross(&inputs(4, 8), &inputs(4, 8), 2, 2)
                .is_err()
        );
    }

    #[test]
    fn cross_query_gradient_matches_finite_differences() {
        let mut layer = cross(4, 2);
        let (q_len, kv_len) = (3, 4);
        let mut queries_in = inputs(6, 8);
        let kv_in = inputs(8, 6);
        let weight = weights(6, 8);

        let (_, cache) = layer
            .forward_train_cross(&queries_in, &kv_in, q_len, kv_len)
            .unwrap();
        let (grad_queries_in, _) = layer.backward_cross(&cache, &weight).unwrap();

        let epsilon = 1e-3;
        for index in [0, 5, 17, 31, 47] {
            let original = queries_in.data[index];

            queries_in.data[index] = original + epsilon;
            let (high, _) = layer
                .forward_train_cross(&queries_in, &kv_in, q_len, kv_len)
                .unwrap();
            queries_in.data[index] = original - epsilon;
            let (low, _) = layer
                .forward_train_cross(&queries_in, &kv_in, q_len, kv_len)
                .unwrap();
            queries_in.data[index] = original;

            let numeric = (objective(&high, &weight) - objective(&low, &weight)) / (2.0 * epsilon);
            assert!(
                (grad_queries_in.data[index] - numeric).abs() < 1e-2,
                "index {index}: {} vs {numeric}",
                grad_queries_in.data[index]
            );
        }
    }

    #[test]
    fn cross_key_side_gradient_matches_finite_differences() {
        let mut layer = cross(4, 2);
        let (q_len, kv_len) = (3, 4);
        let queries_in = inputs(6, 8);
        let mut kv_in = inputs(8, 6);
        let weight = weights(6, 8);

        let (_, cache) = layer
            .forward_train_cross(&queries_in, &kv_in, q_len, kv_len)
            .unwrap();
        let (_, grad_kv_in) = layer.backward_cross(&cache, &weight).unwrap();

        let epsilon = 1e-3;
        for index in [0, 7, 19, 30, 41] {
            let original = kv_in.data[index];

            kv_in.data[index] = original + epsilon;
            let (high, _) = layer
                .forward_train_cross(&queries_in, &kv_in, q_len, kv_len)
                .unwrap();
            kv_in.data[index] = original - epsilon;
            let (low, _) = layer
                .forward_train_cross(&queries_in, &kv_in, q_len, kv_len)
                .unwrap();
            kv_in.data[index] = original;

            let numeric = (objective(&high, &weight) - objective(&low, &weight)) / (2.0 * epsilon);
            assert!(
                (grad_kv_in.data[index] - numeric).abs() < 1e-2,
                "index {index}: {} vs {numeric}",
                grad_kv_in.data[index]
            );
        }
    }

    #[test]
    fn cross_value_weight_gradient_matches_finite_differences() {
        let mut layer = cross(4, 2);
        let (q_len, kv_len) = (3, 4);
        let queries_in = inputs(6, 8);
        let kv_in = inputs(8, 6);
        let weight = weights(6, 8);

        let (_, cache) = layer
            .forward_train_cross(&queries_in, &kv_in, q_len, kv_len)
            .unwrap();
        layer.backward_cross(&cache, &weight).unwrap();

        let epsilon = 1e-3;
        for index in [0, 3, 11, 23] {
            let expected = layer.value.weight.grad.data[index];
            let original = layer.value.weight.value.data[index];

            layer.value.weight.value.data[index] = original + epsilon;
            let (high, _) = layer
                .forward_train_cross(&queries_in, &kv_in, q_len, kv_len)
                .unwrap();
            layer.value.weight.value.data[index] = original - epsilon;
            let (low, _) = layer
                .forward_train_cross(&queries_in, &kv_in, q_len, kv_len)
                .unwrap();
            layer.value.weight.value.data[index] = original;

            let numeric = (objective(&high, &weight) - objective(&low, &weight)) / (2.0 * epsilon);
            assert!(
                (expected - numeric).abs() < 1e-2,
                "index {index}: {expected} vs {numeric}"
            );
        }
    }

    #[test]
    fn grouped_cross_heads_share_one_key_head() {
        // Four query heads over two key/value heads: the shared columns are
        // accumulated into, and a gradient that overwrote instead of adding
        // would come out of this check half the size it should be.
        let mut layer = cross(4, 2);
        let (q_len, kv_len) = (2, 3);
        let queries_in = inputs(2, 8);
        let mut kv_in = inputs(3, 6);
        let weight = weights(2, 8);

        let (_, cache) = layer
            .forward_train_cross(&queries_in, &kv_in, q_len, kv_len)
            .unwrap();
        let (_, grad_kv_in) = layer.backward_cross(&cache, &weight).unwrap();

        let epsilon = 1e-3;
        for index in [1, 9, 14] {
            let original = kv_in.data[index];

            kv_in.data[index] = original + epsilon;
            let (high, _) = layer
                .forward_train_cross(&queries_in, &kv_in, q_len, kv_len)
                .unwrap();
            kv_in.data[index] = original - epsilon;
            let (low, _) = layer
                .forward_train_cross(&queries_in, &kv_in, q_len, kv_len)
                .unwrap();
            kv_in.data[index] = original;

            let numeric = (objective(&high, &weight) - objective(&low, &weight)) / (2.0 * epsilon);
            assert!(
                (grad_kv_in.data[index] - numeric).abs() < 1e-2,
                "index {index}: {} vs {numeric}",
                grad_kv_in.data[index]
            );
        }
    }

    #[test]
    fn rope_can_be_turned_off_for_self_attention() {
        // A set of rows has no order: with rotary positions off, permuting the
        // rows permutes the output and changes nothing else.
        let mut layer = attention(2, 2);
        layer.set_causal(false);
        layer.set_rope_enabled(false);

        let rows = inputs(3, 8);
        let (straight, _) = layer.forward_train(&rows, Layout::default()).unwrap();

        let mut swapped = Matrix::new(3, 8);
        for (target, source) in [0usize, 2, 1].iter().enumerate() {
            swapped.row_mut(target).copy_from_slice(rows.row(*source));
        }
        let (permuted, _) = layer.forward_train(&swapped, Layout::default()).unwrap();

        for (target, source) in [0usize, 2, 1].iter().enumerate() {
            for column in 0..8 {
                let expected = straight.row(*source)[column];
                let actual = permuted.row(target)[column];
                assert!(
                    (expected - actual).abs() < 1e-5,
                    "row {target}, column {column}: {actual} vs {expected}"
                );
            }
        }
    }
}
