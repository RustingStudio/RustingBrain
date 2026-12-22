//! Multi-head latent attention (DeepSeek-V2 style), the host reference.
//!
//! Keys and values come from a low-rank latent `C = RMSNorm(X W_DKV^T)`; one
//! RoPE key of `rope_dim` channels is shared by every head. Training
//! materializes the per-head keys and values; decode caches only the latent
//! and the rotated RoPE key and scores against them in the absorbed form.

use crate::activations::softmax;
use crate::batch::Layout;
use crate::matrix::{Matrix, dot};
use crate::network::NetworkError;
use crate::norm::RmsNorm;
use crate::param::{Linear, Param};
use crate::rope::Rope;
use rand::rngs::StdRng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MlaConfig {
    pub n_heads: usize,
    /// `d_n`, the content part of each head's query and key.
    pub content_dim: usize,
    /// `d_r`, the rotated part; even.
    pub rope_dim: usize,
    /// `d_v`.
    pub value_dim: usize,
    /// `r`, the latent width.
    pub kv_rank: usize,
}

impl MlaConfig {
    pub fn new(
        n_heads: usize,
        content_dim: usize,
        rope_dim: usize,
        value_dim: usize,
        kv_rank: usize,
    ) -> Self {
        Self {
            n_heads,
            content_dim,
            rope_dim,
            value_dim,
            kv_rank,
        }
    }

    /// The Kaze-T-v0.2 layer: 8 heads, 64 + 64 key dims, 128 value dims,
    /// rank 256.
    pub fn kaze() -> Self {
        Self::new(8, 64, 64, 128, 256)
    }

    pub fn validate(&self) -> Result<(), NetworkError> {
        for (name, value) in [
            ("n_heads", self.n_heads),
            ("content_dim", self.content_dim),
            ("rope_dim", self.rope_dim),
            ("value_dim", self.value_dim),
            ("kv_rank", self.kv_rank),
        ] {
            if value == 0 {
                return Err(NetworkError::InvalidConfig(format!(
                    "mla {name} must be non-zero"
                )));
            }
        }
        if !self.rope_dim.is_multiple_of(2) {
            return Err(NetworkError::InvalidConfig(format!(
                "mla rope_dim must be even, got {}",
                self.rope_dim
            )));
        }
        Ok(())
    }

    /// Weights of one layer at model width `d_model`.
    pub fn num_parameters(&self, d_model: usize) -> usize {
        let heads = self.n_heads;
        d_model * heads * (self.content_dim + self.rope_dim)
            + d_model * self.kv_rank
            + d_model * self.rope_dim
            + self.kv_rank
            + self.kv_rank * heads * (self.content_dim + self.value_dim)
            + heads * self.value_dim * d_model
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Mla {
    /// `W_Q`, `d -> H (d_n + d_r)`, each head laid out `[q_n ; q_r]`.
    pub query: Linear,
    /// `W_DKV`, `d -> r`.
    pub down: Linear,
    /// `W_KR`, `d -> d_r`, the shared RoPE key.
    pub rope_key: Linear,
    pub latent_norm: RmsNorm,
    /// `W_UK`, `r -> H d_n`.
    pub key_up: Linear,
    /// `W_UV`, `r -> H d_v`.
    pub value_up: Linear,
    /// `W_O`, `H d_v -> d`.
    pub output: Linear,
    /// Built for `rope_dim` channels.
    pub rope: Rope,
    config: MlaConfig,
}

/// What [`Mla::backward`] needs from [`Mla::forward_train`].
#[derive(Clone, Debug)]
pub struct MlaCache {
    input: Matrix,
    latent_raw: Matrix,
    latent: Matrix,
    query_content: Matrix,
    /// Rotated.
    query_rope: Matrix,
    key_content: Matrix,
    /// Rotated, `[rows, d_r]`.
    key_rope: Matrix,
    values: Matrix,
    /// `[head][row, key]`, as in [`crate::attention::AttentionCache`].
    probabilities: Vec<Matrix>,
    merged: Matrix,
    seq_len: usize,
    /// For a carried chunk, each sequence's history length: then `latent`,
    /// `key_content`, `key_rope` and `values` hold each sequence's history
    /// rows ahead of its own.
    offsets: Option<Vec<usize>>,
}

/// A decode session's history for one MLA layer: per position the normed
/// latent row and the rotated RoPE key, `r + d_r` values. A position a
/// depth-routed pass did not write (a hole, or padding) is not valid: no
/// query reads it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MlaKvCache {
    latents: Vec<f32>,
    rope_keys: Vec<f32>,
    valid: Vec<bool>,
    rank: usize,
    rope_dim: usize,
    length: usize,
}

impl MlaKvCache {
    pub fn new(rank: usize, rope_dim: usize) -> Self {
        Self {
            rank,
            rope_dim,
            ..Self::default()
        }
    }

    pub fn len(&self) -> usize {
        self.length
    }

    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    pub fn truncate(&mut self, positions: usize) {
        self.length = self.length.min(positions);
        self.latents.truncate(self.length * self.rank);
        self.rope_keys.truncate(self.length * self.rope_dim);
        self.valid.truncate(self.length);
    }

    pub fn clear(&mut self) {
        self.truncate(0);
    }

    pub fn append(&mut self, latents: &Matrix, rope_keys: &Matrix) -> Result<(), NetworkError> {
        self.append_flags(latents, rope_keys, &vec![true; latents.rows])
    }

    /// [`append`](Self::append) with each row's validity: an invalid row
    /// takes its position but no query reads it.
    pub(crate) fn append_flags(
        &mut self,
        latents: &Matrix,
        rope_keys: &Matrix,
        valid: &[bool],
    ) -> Result<(), NetworkError> {
        if latents.cols != self.rank
            || rope_keys.cols != self.rope_dim
            || valid.len() != latents.rows
        {
            return Err(NetworkError::InvalidConfig(format!(
                "mla cache expected {} latent and {} rope columns, got {} and {}",
                self.rank, self.rope_dim, latents.cols, rope_keys.cols
            )));
        }
        self.latents.extend_from_slice(&latents.data);
        self.rope_keys.extend_from_slice(&rope_keys.data);
        self.valid.extend_from_slice(valid);
        self.length += latents.rows;
        Ok(())
    }

    /// Advances `rows` positions that the tokens there skipped (depth
    /// routing): zero rows no query reads.
    pub(crate) fn skip(&mut self, rows: usize) {
        self.latents
            .resize(self.latents.len() + rows * self.rank, 0.0);
        self.rope_keys
            .resize(self.rope_keys.len() + rows * self.rope_dim, 0.0);
        self.valid.resize(self.valid.len() + rows, false);
        self.length += rows;
    }

    /// Per position, whether a query reads it.
    pub fn valid(&self) -> &[bool] {
        &self.valid
    }

    pub fn latents(&self) -> &[f32] {
        &self.latents
    }

    pub fn rope_keys(&self) -> &[f32] {
        &self.rope_keys
    }
}

/// Per sequence, the history rows ahead of its own in the joined matrices of
/// a carried chunk, and where its joined rows start; no history without
/// `offsets`.
fn joined_layout(
    offsets: Option<&[usize]>,
    rows: usize,
    seq_len: usize,
) -> (Vec<usize>, Vec<usize>) {
    let history = offsets.map_or_else(|| vec![0; rows / seq_len.max(1)], <[usize]>::to_vec);
    let bases = history
        .iter()
        .scan(0, |next, &before| {
            let base = *next;
            *next += before + seq_len;
            Some(base)
        })
        .collect();
    (history, bases)
}

/// The chunk's own rows of a joined matrix, `[sequences * seq_len, cols]`.
fn own_rows(joined: &Matrix, history: &[usize], bases: &[usize], seq_len: usize) -> Matrix {
    let mut data = Vec::with_capacity(history.len() * seq_len * joined.cols);
    for (&before, &base) in history.iter().zip(bases) {
        let first = (base + before) * joined.cols;
        data.extend_from_slice(&joined.data[first..first + seq_len * joined.cols]);
    }
    Matrix::from_vec(history.len() * seq_len, joined.cols, data)
}

fn add(target: &mut Matrix, other: &Matrix) {
    for (slot, value) in target.data.iter_mut().zip(&other.data) {
        *slot += value;
    }
}

impl Mla {
    pub fn new(
        config: &MlaConfig,
        d_model: usize,
        max_seq_len: usize,
        rope_base: f32,
        rng: &mut StdRng,
    ) -> Result<Self, NetworkError> {
        config.validate()?;
        let heads = config.n_heads;
        Ok(Self {
            query: Linear::new(d_model, heads * (config.content_dim + config.rope_dim), rng),
            down: Linear::new(d_model, config.kv_rank, rng),
            rope_key: Linear::new(d_model, config.rope_dim, rng),
            latent_norm: RmsNorm::new(config.kv_rank, 1e-6),
            key_up: Linear::new(config.kv_rank, heads * config.content_dim, rng),
            value_up: Linear::new(config.kv_rank, heads * config.value_dim, rng),
            output: Linear::new(heads * config.value_dim, d_model, rng),
            rope: Rope::new(config.rope_dim, max_seq_len, rope_base)?,
            config: config.clone(),
        })
    }

    pub fn config(&self) -> &MlaConfig {
        &self.config
    }

    pub fn d_model(&self) -> usize {
        self.query.in_features()
    }

    pub fn new_cache(&self) -> MlaKvCache {
        MlaKvCache::new(self.config.kv_rank, self.config.rope_dim)
    }

    fn scale(&self) -> f32 {
        ((self.config.content_dim + self.config.rope_dim) as f32)
            .sqrt()
            .recip()
    }

    /// Splits `X W_Q^T` into the content and rotated halves, and rotates the
    /// latter. `positions` holds each sequence's first position, `None` is
    /// zero for every one of a packed batch of `seq_len` rows per sequence.
    fn queries(
        &self,
        input: &Matrix,
        positions: Option<&[usize]>,
        seq_len: usize,
    ) -> Result<(Matrix, Matrix), NetworkError> {
        let MlaConfig {
            n_heads,
            content_dim,
            rope_dim,
            ..
        } = self.config;
        let projected = self.query.forward(input);
        let width = content_dim + rope_dim;
        let mut content = Matrix::new(input.rows, n_heads * content_dim);
        let mut rope = Matrix::new(input.rows, n_heads * rope_dim);
        for row in 0..input.rows {
            let source = projected.row(row);
            for head in 0..n_heads {
                let head_row = &source[head * width..][..width];
                content.row_mut(row)[head * content_dim..][..content_dim]
                    .copy_from_slice(&head_row[..content_dim]);
                rope.row_mut(row)[head * rope_dim..][..rope_dim]
                    .copy_from_slice(&head_row[content_dim..]);
            }
        }
        match positions {
            Some(offsets) => self.rope.apply_at(&mut rope, n_heads, offsets, 1.0)?,
            None => self.rope.apply_batched(&mut rope, n_heads, seq_len)?,
        }
        Ok((content, rope))
    }

    pub fn forward_train(
        &self,
        input: &Matrix,
        layout: Layout<'_>,
    ) -> Result<(Matrix, MlaCache), NetworkError> {
        self.forward_joined(input, layout, None)
    }

    /// [`forward_train`](Self::forward_train) for the next chunk of each
    /// sequence: its rows read `states[s]`'s history too and are appended to
    /// it, the rows `layout` marks invalid (padding, holes of a routed pass)
    /// as positions no query reads. The
    /// history is a constant: no gradient reaches it, while `W_UK` and
    /// `W_UV`, which expand it again, learn from it.
    pub(crate) fn forward_train_carried(
        &self,
        input: &Matrix,
        layout: Layout<'_>,
        states: &mut [&mut MlaKvCache],
    ) -> Result<(Matrix, MlaCache), NetworkError> {
        self.forward_joined(input, layout, Some(states))
    }

    fn forward_joined(
        &self,
        input: &Matrix,
        layout: Layout<'_>,
        states: Option<&mut [&mut MlaKvCache]>,
    ) -> Result<(Matrix, MlaCache), NetworkError> {
        layout.check(input.rows)?;
        let seq_len = layout.seq_len(input.rows);
        let MlaConfig {
            n_heads,
            content_dim,
            rope_dim,
            value_dim,
            kv_rank,
        } = self.config;
        let offsets: Option<Vec<usize>> = states
            .as_ref()
            .map(|states| states.iter().map(|cache| cache.len()).collect());
        if let Some(offsets) = &offsets
            && offsets.len() * seq_len != input.rows
        {
            return Err(NetworkError::InvalidConfig(format!(
                "a carried chunk needs one state per sequence, got {} for {}",
                offsets.len(),
                input.rows / seq_len.max(1)
            )));
        }
        let (query_content, query_rope) = self.queries(input, offsets.as_deref(), seq_len)?;
        let latent_raw = self.down.forward(input);
        let latent = self.latent_norm.forward(&latent_raw);
        let mut key_rope = self.rope_key.forward(input);
        match &offsets {
            Some(offsets) => self.rope.apply_at(&mut key_rope, 1, offsets, 1.0)?,
            None => self.rope.apply_batched(&mut key_rope, 1, seq_len)?,
        }
        // A key a query may read: not padding, not a hole of a routed pass.
        let mut readable: Vec<bool> = (0..input.rows).map(|row| layout.is_valid(row)).collect();
        let (latent, key_rope) = match states {
            Some(states) => {
                let (mut latents, mut rope_keys, mut joined_valid) =
                    (Vec::new(), Vec::new(), Vec::new());
                for (sequence, cache) in states.iter_mut().enumerate() {
                    let own = |m: &Matrix| {
                        let span = sequence * seq_len * m.cols..(sequence + 1) * seq_len * m.cols;
                        Matrix::from_vec(seq_len, m.cols, m.data[span].to_vec())
                    };
                    let flags = &readable[sequence * seq_len..(sequence + 1) * seq_len];
                    cache.append_flags(&own(&latent), &own(&key_rope), flags)?;
                    latents.extend_from_slice(cache.latents());
                    rope_keys.extend_from_slice(cache.rope_keys());
                    joined_valid.extend_from_slice(cache.valid());
                }
                readable = joined_valid;
                let joined = latents.len() / kv_rank;
                (
                    Matrix::from_vec(joined, kv_rank, latents),
                    Matrix::from_vec(joined, rope_dim, rope_keys),
                )
            }
            None => (latent, key_rope),
        };
        let key_content = self.key_up.forward(&latent);
        let values = self.value_up.forward(&latent);
        let (history, bases) = joined_layout(offsets.as_deref(), input.rows, seq_len);

        let scale = self.scale();
        let mut probabilities = Vec::with_capacity(n_heads);
        let mut merged = Matrix::new(input.rows, n_heads * value_dim);
        let width = seq_len + history.iter().copied().max().unwrap_or(0);
        for head in 0..n_heads {
            let mut weights = Matrix::new(input.rows, width);
            // An invalid row is no query: its weights stay zero.
            for row in (0..input.rows).filter(|&row| layout.is_valid(row)) {
                let sequence = row / seq_len;
                let start = bases[sequence];
                let visible = history[sequence] + row % seq_len + 1;
                let qn = &query_content.row(row)[head * content_dim..][..content_dim];
                let qr = &query_rope.row(row)[head * rope_dim..][..rope_dim];
                let scores = &mut weights.row_mut(row)[..visible];
                for (offset, slot) in scores.iter_mut().enumerate() {
                    let key = start + offset;
                    *slot = if readable[key] {
                        let kn = &key_content.row(key)[head * content_dim..][..content_dim];
                        (dot(qn, kn) + dot(qr, key_rope.row(key))) * scale
                    } else {
                        f32::NEG_INFINITY
                    };
                }
                softmax(scores);
                let out = &mut merged.row_mut(row)[head * value_dim..][..value_dim];
                for (offset, &weight) in scores.iter().enumerate() {
                    let value = &values.row(start + offset)[head * value_dim..][..value_dim];
                    for (slot, &v) in out.iter_mut().zip(value) {
                        *slot += weight * v;
                    }
                }
            }
            probabilities.push(weights);
        }

        let output = self.output.forward(&merged);
        Ok((
            output,
            MlaCache {
                input: input.clone(),
                latent_raw,
                latent,
                query_content,
                query_rope,
                key_content,
                key_rope,
                values,
                probabilities,
                merged,
                seq_len,
                offsets,
            },
        ))
    }

    /// Incremental forward against the latent cache. `input` holds the new
    /// tokens only. Old keys are never expanded: each head's content query is
    /// pulled back through `W_UK` onto the latent, and the attention-weighted
    /// latent is pushed through `W_UV` afterwards.
    // ponytail: reads the host weights and ignores LoRA adapters on key_up and
    // value_up; merge adapters before decoding with them.
    pub fn forward_cached(
        &self,
        input: &Matrix,
        cache: &mut MlaKvCache,
    ) -> Result<Matrix, NetworkError> {
        let MlaConfig {
            n_heads,
            content_dim,
            rope_dim,
            value_dim,
            kv_rank,
        } = self.config;
        let offset = cache.len();
        let (query_content, query_rope) = self.queries(input, Some(&[offset]), input.rows)?;
        let latent = self.latent_norm.forward(&self.down.forward(input));
        let mut key_rope = self.rope_key.forward(input);
        self.rope.apply(&mut key_rope, 1, offset)?;
        cache.append(&latent, &key_rope)?;

        let key_up = &self.key_up.weight.value;
        let value_up = &self.value_up.weight.value;
        let scale = self.scale();
        let mut merged = Matrix::new(input.rows, n_heads * value_dim);
        let mut absorbed = vec![0.0f32; kv_rank];
        let mut mix = vec![0.0f32; kv_rank];
        for row in 0..input.rows {
            let visible = offset + row + 1;
            for head in 0..n_heads {
                let qn = &query_content.row(row)[head * content_dim..][..content_dim];
                let qr = &query_rope.row(row)[head * rope_dim..][..rope_dim];
                absorbed.fill(0.0);
                for (channel, &q) in qn.iter().enumerate() {
                    for (slot, &w) in absorbed
                        .iter_mut()
                        .zip(key_up.row(head * content_dim + channel))
                    {
                        *slot += q * w;
                    }
                }
                let mut scores: Vec<f32> = (0..visible)
                    .map(|key| {
                        if !cache.valid[key] {
                            return f32::NEG_INFINITY;
                        }
                        let latent = &cache.latents[key * kv_rank..][..kv_rank];
                        let rope = &cache.rope_keys[key * rope_dim..][..rope_dim];
                        (dot(&absorbed, latent) + dot(qr, rope)) * scale
                    })
                    .collect();
                softmax(&mut scores);
                mix.fill(0.0);
                for (key, &weight) in scores.iter().enumerate() {
                    let latent = &cache.latents[key * kv_rank..][..kv_rank];
                    for (slot, &c) in mix.iter_mut().zip(latent) {
                        *slot += weight * c;
                    }
                }
                let out = &mut merged.row_mut(row)[head * value_dim..][..value_dim];
                for (channel, slot) in out.iter_mut().enumerate() {
                    *slot = dot(value_up.row(head * value_dim + channel), &mix);
                }
            }
        }

        Ok(self.output.forward(&merged))
    }

    /// Accumulates every weight gradient and returns `dL/dinput`.
    pub fn backward(
        &mut self,
        cache: &MlaCache,
        grad_output: &Matrix,
    ) -> Result<Matrix, NetworkError> {
        let MlaConfig {
            n_heads,
            content_dim,
            rope_dim,
            value_dim,
            ..
        } = self.config;
        let rows = cache.input.rows;
        let seq_len = cache.seq_len;
        let scale = self.scale();
        let grad_merged = self.output.backward(&cache.merged, grad_output);
        let joined = cache.latent.rows;
        let offsets = cache.offsets.as_deref();
        let (history, bases) = joined_layout(offsets, rows, seq_len);

        let mut grad_query_content = Matrix::new(rows, n_heads * content_dim);
        let mut grad_query_rope = Matrix::new(rows, n_heads * rope_dim);
        let mut grad_key_content = Matrix::new(joined, n_heads * content_dim);
        let mut grad_key_rope = Matrix::new(joined, rope_dim);
        let mut grad_values = Matrix::new(joined, n_heads * value_dim);
        let mut grad_scores = vec![0.0f32; cache.probabilities[0].cols];

        for head in 0..n_heads {
            let probabilities = &cache.probabilities[head];
            let (cn, cr, cv) = (head * content_dim, head * rope_dim, head * value_dim);
            for row in 0..rows {
                let sequence = row / seq_len;
                let start = bases[sequence];
                let visible = history[sequence] + row % seq_len + 1;
                let weights = &probabilities.row(row)[..visible];
                let upstream = &grad_merged.row(row)[cv..][..value_dim];
                let scores = &mut grad_scores[..visible];
                for (offset, slot) in scores.iter_mut().enumerate() {
                    let key = start + offset;
                    *slot = dot(upstream, &cache.values.row(key)[cv..][..value_dim]);
                    for (g, &u) in grad_values.row_mut(key)[cv..][..value_dim]
                        .iter_mut()
                        .zip(upstream)
                    {
                        *g += weights[offset] * u;
                    }
                }
                let mean = dot(weights, scores);
                for (slot, &weight) in scores.iter_mut().zip(weights) {
                    *slot = weight * (*slot - mean) * scale;
                }
                let qn = &cache.query_content.row(row)[cn..][..content_dim];
                let qr = &cache.query_rope.row(row)[cr..][..rope_dim];
                for (offset, &ds) in scores.iter().enumerate() {
                    let key = start + offset;
                    let kn = &cache.key_content.row(key)[cn..][..content_dim];
                    let kr = cache.key_rope.row(key);
                    for (g, &k) in grad_query_content.row_mut(row)[cn..][..content_dim]
                        .iter_mut()
                        .zip(kn)
                    {
                        *g += ds * k;
                    }
                    for (g, &k) in grad_query_rope.row_mut(row)[cr..][..rope_dim]
                        .iter_mut()
                        .zip(kr)
                    {
                        *g += ds * k;
                    }
                    for (g, &q) in grad_key_content.row_mut(key)[cn..][..content_dim]
                        .iter_mut()
                        .zip(qn)
                    {
                        *g += ds * q;
                    }
                    // The RoPE key is shared, so every head adds into it.
                    for (g, &q) in grad_key_rope.row_mut(key).iter_mut().zip(qr) {
                        *g += ds * q;
                    }
                }
            }
        }

        // Only a chunk's own rows pass a gradient back to its input.
        let own = |m: Matrix| match offsets {
            Some(_) => own_rows(&m, &history, &bases, seq_len),
            None => m,
        };
        let mut grad_key_rope = own(grad_key_rope);
        match offsets {
            Some(offsets) => {
                self.rope
                    .apply_at(&mut grad_query_rope, n_heads, offsets, -1.0)?;
                self.rope.apply_at(&mut grad_key_rope, 1, offsets, -1.0)?;
            }
            None => {
                self.rope
                    .apply_inverse_batched(&mut grad_query_rope, n_heads, seq_len)?;
                self.rope
                    .apply_inverse_batched(&mut grad_key_rope, 1, seq_len)?;
            }
        }

        let width = content_dim + rope_dim;
        let mut grad_query = Matrix::new(rows, n_heads * width);
        for row in 0..rows {
            for head in 0..n_heads {
                let target = &mut grad_query.row_mut(row)[head * width..][..width];
                target[..content_dim].copy_from_slice(
                    &grad_query_content.row(row)[head * content_dim..][..content_dim],
                );
                target[content_dim..]
                    .copy_from_slice(&grad_query_rope.row(row)[head * rope_dim..][..rope_dim]);
            }
        }

        let mut grad_latent = self.key_up.backward(&cache.latent, &grad_key_content);
        let from_values = self.value_up.backward(&cache.latent, &grad_values);
        add(&mut grad_latent, &from_values);
        let grad_latent = own(grad_latent);
        let grad_latent_raw = self.latent_norm.backward(&cache.latent_raw, &grad_latent);

        let mut grad_input = self.query.backward(&cache.input, &grad_query);
        add(
            &mut grad_input,
            &self.down.backward(&cache.input, &grad_latent_raw),
        );
        add(
            &mut grad_input,
            &self.rope_key.backward(&cache.input, &grad_key_rope),
        );
        Ok(grad_input)
    }

    pub(crate) fn linears_mut(&mut self) -> Vec<&mut Linear> {
        vec![
            &mut self.query,
            &mut self.down,
            &mut self.rope_key,
            &mut self.key_up,
            &mut self.value_up,
            &mut self.output,
        ]
    }

    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        let mut params = self.query.params_mut();
        params.extend(self.down.params_mut());
        params.extend(self.rope_key.params_mut());
        params.extend(self.latent_norm.params_mut());
        params.extend(self.key_up.params_mut());
        params.extend(self.value_up.params_mut());
        params.extend(self.output.params_mut());
        params
    }

    pub fn num_parameters(&self) -> usize {
        self.config.num_parameters(self.d_model())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    fn small() -> MlaConfig {
        MlaConfig::new(2, 4, 4, 8, 6)
    }

    fn layer(config: &MlaConfig, d_model: usize) -> Mla {
        let mut rng = StdRng::seed_from_u64(5);
        Mla::new(config, d_model, 32, 10000.0, &mut rng).unwrap()
    }

    fn inputs(tokens: usize, d_model: usize) -> Matrix {
        Matrix::from_vec(
            tokens,
            d_model,
            (0..tokens * d_model)
                .map(|i| ((i * 37) % 23) as f32 / 11.0 - 1.0)
                .collect(),
        )
    }

    /// Plain multi-head attention written out row by row: head `h` has the
    /// query `X W_Q^T` and the key `[C W_UK^T ; X W_KR^T]`, with the last
    /// `d_r` dims of both rotated by the textbook rotate-half formula.
    fn reference(layer: &Mla, input: &Matrix) -> Matrix {
        let MlaConfig {
            n_heads,
            content_dim: dn,
            rope_dim: dr,
            value_dim: dv,
            ..
        } = layer.config;
        let width = dn + dr;
        let latent = layer.latent_norm.forward(&layer.down.forward(input));
        let q = layer.query.forward(input);
        let kn = layer.key_up.forward(&latent);
        let kr = layer.rope_key.forward(input);
        let v = layer.value_up.forward(&latent);
        let rotate = |x: &[f32], position: usize| -> Vec<f32> {
            let half = dr / 2;
            let mut out = x.to_vec();
            for c in 0..half {
                let angle = position as f32 * 10000f32.powf(-2.0 * c as f32 / dr as f32);
                let (sin, cos) = angle.sin_cos();
                out[c] = x[c] * cos - x[c + half] * sin;
                out[c + half] = x[c + half] * cos + x[c] * sin;
            }
            out
        };
        let mut merged = Matrix::new(input.rows, n_heads * dv);
        for h in 0..n_heads {
            for i in 0..input.rows {
                let qi = &q.row(i)[h * width..][..width];
                let mut query = qi[..dn].to_vec();
                query.extend(rotate(&qi[dn..], i));
                let mut scores: Vec<f32> = (0..=i)
                    .map(|j| {
                        let mut key = kn.row(j)[h * dn..][..dn].to_vec();
                        key.extend(rotate(kr.row(j), j));
                        dot(&query, &key) / (width as f32).sqrt()
                    })
                    .collect();
                softmax(&mut scores);
                for (j, p) in scores.iter().enumerate() {
                    for e in 0..dv {
                        merged.row_mut(i)[h * dv + e] += p * v.row(j)[h * dv + e];
                    }
                }
            }
        }
        layer.output.forward(&merged)
    }

    fn assert_close(a: &Matrix, b: &Matrix, tolerance: f32) {
        assert_eq!((a.rows, a.cols), (b.rows, b.cols));
        for (index, (x, y)) in a.data.iter().zip(&b.data).enumerate() {
            assert!((x - y).abs() < tolerance, "index {index}: {x} vs {y}");
        }
    }

    #[test]
    fn an_mla_layer_with_full_rank_latent_matches_plain_attention() {
        let d_model = 8;
        let mut layer = layer(&MlaConfig::new(2, 4, 4, 8, d_model), d_model);
        let mut identity = Matrix::new(d_model, d_model);
        for i in 0..d_model {
            identity.row_mut(i)[i] = 1.0;
        }
        layer.down.weight.value = identity;
        let input = inputs(6, d_model);
        let (output, _) = layer.forward_train(&input, Layout::default()).unwrap();
        assert_close(&output, &reference(&layer, &input), 1e-5);
    }

    #[test]
    fn cached_decode_matches_the_training_forward() {
        let layer = layer(&small(), 16);
        let input = inputs(12, 16);
        let (expected, _) = layer.forward_train(&input, Layout::default()).unwrap();
        let mut cache = layer.new_cache();
        for row in 0..12 {
            let token = Matrix::from_vec(1, 16, input.row(row).to_vec());
            let got = layer.forward_cached(&token, &mut cache).unwrap();
            for (x, y) in got.data.iter().zip(expected.row(row)) {
                assert!((x - y).abs() < 1e-4, "row {row}: {x} vs {y}");
            }
        }
        assert_eq!(cache.len(), 12);

        // A prefill of several rows, then one more, agrees too.
        let mut prefill = layer.new_cache();
        let head = Matrix::from_vec(7, 16, input.data[..7 * 16].to_vec());
        let got = layer.forward_cached(&head, &mut prefill).unwrap();
        assert_close(
            &got,
            &Matrix::from_vec(7, 16, expected.data[..7 * 16].to_vec()),
            1e-4,
        );
    }

    #[test]
    fn the_future_does_not_leak() {
        let layer = layer(&small(), 16);
        let input = inputs(10, 16);
        let (before, _) = layer.forward_train(&input, Layout::default()).unwrap();
        let mut edited = input.clone();
        edited.row_mut(7).iter_mut().for_each(|v| *v += 0.5);
        let (after, _) = layer.forward_train(&edited, Layout::default()).unwrap();
        assert_eq!(before.data[..7 * 16], after.data[..7 * 16]);
        assert_ne!(before.row(7), after.row(7));
    }

    #[test]
    fn packed_sequences_do_not_see_each_other() {
        let layer = layer(&small(), 16);
        let input = inputs(8, 16);
        let (packed, _) = layer.forward_train(&input, Layout::single(4)).unwrap();
        let tail = Matrix::from_vec(4, 16, input.data[4 * 16..].to_vec());
        let (alone, _) = layer.forward_train(&tail, Layout::default()).unwrap();
        assert_close(
            &Matrix::from_vec(4, 16, packed.data[4 * 16..].to_vec()),
            &alone,
            1e-5,
        );
    }

    fn objective(layer: &Mla, input: &Matrix) -> f32 {
        layer
            .forward_train(input, Layout::default())
            .unwrap()
            .0
            .data
            .iter()
            .sum()
    }

    /// The spec's gradient-test shape: `d = 16`, 2 heads, `d_n = d_r = 4`,
    /// `d_v = 8`, `r = 6`, 5 rows; sum-of-outputs loss.
    fn trained() -> (Mla, Matrix, Matrix) {
        let mut layer = layer(&small(), 16);
        // A gain away from one, so its gradient is not hidden by symmetry.
        for (index, gain) in layer.latent_norm.weight.value.data.iter_mut().enumerate() {
            *gain = 0.5 + 0.2 * index as f32;
        }
        let input = inputs(5, 16);
        let (output, cache) = layer.forward_train(&input, Layout::default()).unwrap();
        let grad_output = Matrix::from_vec(output.rows, output.cols, vec![1.0; output.data.len()]);
        let grad_input = layer.backward(&cache, &grad_output).unwrap();
        (layer, input, grad_input)
    }

    fn check_weight(pick: fn(&mut Mla) -> &mut Param) {
        let (mut layer, input, _) = trained();
        let analytic = pick(&mut layer).grad.data.clone();
        let epsilon = 1e-3;
        for (index, &expected) in analytic.iter().enumerate() {
            let mut probe = layer.clone();
            pick(&mut probe).value.data[index] += epsilon;
            let high = objective(&probe, &input);
            pick(&mut probe).value.data[index] -= 2.0 * epsilon;
            let low = objective(&probe, &input);
            let numeric = (high - low) / (2.0 * epsilon);
            assert!(
                (expected - numeric).abs() < 2e-2,
                "index {index}: {expected} vs {numeric}"
            );
        }
    }

    #[test]
    fn backward_matches_finite_differences() {
        let (layer, input, grad_input) = trained();
        let epsilon = 1e-3;
        for index in 0..input.data.len() {
            let mut bumped = input.clone();
            bumped.data[index] += epsilon;
            let high = objective(&layer, &bumped);
            bumped.data[index] -= 2.0 * epsilon;
            let low = objective(&layer, &bumped);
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
        check_weight(|layer| &mut layer.query.weight);
    }

    #[test]
    fn down_projection_gradient_matches_finite_differences() {
        check_weight(|layer| &mut layer.down.weight);
    }

    #[test]
    fn rope_key_gradient_matches_finite_differences() {
        check_weight(|layer| &mut layer.rope_key.weight);
    }

    #[test]
    fn key_up_gradient_matches_finite_differences() {
        check_weight(|layer| &mut layer.key_up.weight);
    }

    #[test]
    fn value_up_gradient_matches_finite_differences() {
        check_weight(|layer| &mut layer.value_up.weight);
    }

    #[test]
    fn output_weight_gradient_matches_finite_differences() {
        check_weight(|layer| &mut layer.output.weight);
    }

    #[test]
    fn latent_norm_gain_gradient_matches_finite_differences() {
        check_weight(|layer| &mut layer.latent_norm.weight);
    }

    #[test]
    fn packed_backward_matches_one_sequence_at_a_time() {
        let mut packed = layer(&small(), 16);
        let input = inputs(8, 16);
        let (output, cache) = packed.forward_train(&input, Layout::single(4)).unwrap();
        let ones = Matrix::from_vec(output.rows, output.cols, vec![1.0; output.data.len()]);
        let grad = packed.backward(&cache, &ones).unwrap();

        let mut single = layer(&small(), 16);
        let mut expected = Vec::new();
        for half in 0..2 {
            let part = Matrix::from_vec(4, 16, input.data[half * 64..][..64].to_vec());
            let (out, cache) = single.forward_train(&part, Layout::default()).unwrap();
            let ones = Matrix::from_vec(out.rows, out.cols, vec![1.0; out.data.len()]);
            expected.extend(single.backward(&cache, &ones).unwrap().data);
        }
        assert_close(&grad, &Matrix::from_vec(8, 16, expected), 1e-4);
        assert_close(&packed.query.weight.grad, &single.query.weight.grad, 1e-4);
    }

    #[test]
    fn the_kaze_layer_has_2_818_304_weights() {
        assert_eq!(MlaConfig::kaze().num_parameters(1024), 2_818_304);
    }
}
