//! Hashed n-gram memory fused into the hidden stream through a context gate,
//! after Engram (`engram_demo_v1.py`, deepseek-ai/Engram).
//!
//! Each token reads one row of every table: for order `n` and head `k` the row
//! of a hash of the `n` tokens ending at it. The rows are concatenated into
//! `m_t` and a [`MemoryFusion`] adds `a_t * (W_V m_t + b_V)` to the stream,
//! with `a_t` a sigmoid gate that compares the stream with `W_K m_t + b_K`.
//!
//! The tables live here, on the host, never on a device: [`NgramMemory`]
//! computes the row indices, gathers the rows a batch reads and applies
//! row-wise Adagrad to them. The fusion weights are model parameters, held by
//! [`TransformerLm`](crate::transformer::TransformerLm).

use crate::batch::TokenBatch;
use crate::gated_delta::{normal, sigmoid};
use crate::matrix::Matrix;
use crate::network::NetworkError;
use crate::norm::RmsNorm;
use crate::param::{Linear, Param};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{self, Write};
use std::path::Path;

/// The shape of an n-gram memory and where it joins the stream.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct NgramMemoryConfig {
    /// Window lengths: 2 is the previous token and the current one.
    pub orders: Vec<usize>,
    /// Tables per order, each with its own prime size.
    pub heads: usize,
    /// The least rows of a table; each table has the next unused prime at or
    /// above it.
    pub rows: usize,
    /// Values per row.
    pub width: usize,
    /// The id positions before the stream hash as: `<|endoftext|>`.
    pub pad_id: u32,
    /// Seeds the hash multipliers and the initial tables. The multipliers and
    /// primes are saved with the tables.
    pub seed: u64,
    /// Block indices a fusion point runs before. One inside the loop must be
    /// the loop's first block; it then fuses at every pass a token takes.
    pub fuse_before: Vec<usize>,
}

impl Default for NgramMemoryConfig {
    /// Kaze-T v0.3: orders 2 and 3, four heads of 3,906,250+ rows of 16, about
    /// 500M values (2.0 GB as FP32), fused after block 0 and at the loop entry.
    fn default() -> Self {
        Self {
            orders: vec![2, 3],
            heads: 4,
            rows: 3_906_250,
            width: 16,
            pad_id: 49_147,
            seed: 0,
            fuse_before: vec![1, 3],
        }
    }
}

impl NgramMemoryConfig {
    /// Tables in all: one per order and head.
    pub fn tables(&self) -> usize {
        self.orders.len().saturating_mul(self.heads)
    }

    /// Values one token reads, the width of `m_t`.
    pub fn token_width(&self) -> usize {
        self.tables().saturating_mul(self.width)
    }

    pub(crate) fn validate(&self, vocab_size: usize) -> Result<(), NetworkError> {
        if self.orders.is_empty()
            || self.orders.contains(&0)
            || self.heads == 0
            || self.rows == 0
            || self.width == 0
        {
            return Err(NetworkError::InvalidConfig(format!(
                "an n-gram memory needs orders of at least 1, heads, rows and width: {self:?}"
            )));
        }
        // Caps the work before anything is sized from the config: one prime
        // search per table, and fusion weights of token_width x d_model.
        if self.tables() > MAX_TABLES || self.width > MAX_WIDTH {
            return Err(NetworkError::InvalidConfig(format!(
                "an n-gram memory has at most {MAX_TABLES} tables (orders x heads) of rows at \
                 most {MAX_WIDTH} wide, got {} orders x {} heads, width {}",
                self.orders.len(),
                self.heads,
                self.width
            )));
        }
        if self.orders.iter().any(|&order| order > MAX_ORDER) {
            return Err(NetworkError::InvalidConfig(format!(
                "n-gram memory orders go up to {MAX_ORDER}, got {:?}",
                self.orders
            )));
        }
        // Each table holds at least `rows` rows, and u32::MAX marks "no row".
        let rows = self
            .orders
            .len()
            .checked_mul(self.heads)
            .and_then(|tables| tables.checked_mul(self.rows));
        if rows.is_none_or(|rows| rows >= u32::MAX as usize) {
            return Err(NetworkError::InvalidConfig(format!(
                "an n-gram memory of {} orders, {} heads and {} rows per table does not fit a \
                 u32 row index",
                self.orders.len(),
                self.heads,
                self.rows
            )));
        }
        if self.pad_id as usize >= vocab_size {
            return Err(NetworkError::InvalidConfig(format!(
                "the n-gram memory's pad_id {} is outside the vocabulary of {vocab_size}",
                self.pad_id
            )));
        }
        Ok(())
    }
}

/// The longest window an n-gram memory hashes.
const MAX_ORDER: usize = 32;
/// The most tables (orders x heads) of one n-gram memory. Kaze-T has 8.
const MAX_TABLES: usize = 1024;
/// The most values in one table row. Kaze-T has 16.
const MAX_WIDTH: usize = 4096;

/// Row-wise Adagrad's epsilon, PyTorch's Adagrad default.
const ADAGRAD_EPS: f32 = 1e-10;
const MAGIC: &[u8; 8] = b"RBNGM001";

/// The JSON preamble of a memory file.
#[derive(Serialize, Deserialize)]
struct Header {
    config: NgramMemoryConfig,
    vocab_size: usize,
    multipliers: Vec<u64>,
    primes: Vec<u64>,
}

enum Storage {
    Owned {
        tables: Vec<f32>,
        /// One Adagrad sum of squares per row.
        accumulators: Vec<f32>,
    },
    /// A read-only file: the tables start at byte `start`.
    Mapped { map: memmap2::Mmap, start: usize },
}

/// Host-side tables. Never on the device.
pub struct NgramMemory {
    config: NgramMemoryConfig,
    vocab_size: usize,
    /// One odd multiplier per window position, shared by every order and head.
    multipliers: Vec<u64>,
    /// The size of each table, order-major.
    primes: Vec<u64>,
    /// The first global row of each table.
    offsets: Vec<u32>,
    storage: Storage,
    /// Gradient summed per row since the last step.
    pending: HashMap<u32, Vec<f32>>,
}

/// Whether `n` is prime, by trial division: the sizes here are millions.
fn is_prime(n: u64) -> bool {
    n >= 2
        && (2..)
            .take_while(|d| d * d <= n)
            .all(|d| !n.is_multiple_of(d))
}

/// The size of every table, order-major: the next primes at or above `rows`,
/// each used once.
fn table_primes(config: &NgramMemoryConfig) -> Vec<u64> {
    let mut next = config.rows as u64;
    (0..config.tables())
        .map(|_| {
            while !is_prime(next) {
                next += 1;
            }
            next += 1;
            next - 1
        })
        .collect()
}

/// Engram's multipliers are odd, `2r + 1` with `r` below this, small enough
/// that `id * M` stays in range.
fn multiplier_half(vocab_size: usize) -> u64 {
    ((u64::MAX / vocab_size.max(1) as u64) / 2).max(1)
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

impl NgramMemory {
    /// Fresh tables drawn `N(0, 1)`, as Engram's `nn.Embedding`.
    pub fn new(config: NgramMemoryConfig, vocab_size: usize) -> Result<Self, NetworkError> {
        config.validate(vocab_size)?;
        let mut rng = StdRng::seed_from_u64(config.seed);
        let half = multiplier_half(vocab_size);
        let window = config.orders.iter().copied().max().unwrap_or(0);
        let multipliers = (0..window)
            .map(|_| 2 * rng.gen_range(0..half) + 1)
            .collect();
        let primes = table_primes(&config);
        let total = primes.iter().sum::<u64>() as usize;
        let tables = (0..total * config.width)
            .map(|_| normal(&mut rng, 1.0))
            .collect();
        let storage = Storage::Owned {
            tables,
            accumulators: vec![0.0; total],
        };
        Self::assemble(config, vocab_size, multipliers, primes, storage)
            .map_err(|error| NetworkError::InvalidConfig(error.to_string()))
    }

    fn assemble(
        config: NgramMemoryConfig,
        vocab_size: usize,
        multipliers: Vec<u64>,
        primes: Vec<u64>,
        storage: Storage,
    ) -> io::Result<Self> {
        let window = config.orders.iter().copied().max().unwrap_or(0);
        // A file's primes and multipliers are what `new` makes from its
        // config: the config bounds them, so nothing else needs trusting.
        // The cheap checks come first, so the prime search below only runs
        // for a header whose lists and file size already fit its shape.
        let half = multiplier_half(vocab_size);
        let mismatch = || invalid("the n-gram memory's hash constants do not fit its shape");
        if primes.len() != config.tables()
            || multipliers.len() != window
            || multipliers.iter().any(|&m| m % 2 == 0 || m / 2 >= half)
        {
            return Err(mismatch());
        }
        let mut offsets = Vec::with_capacity(primes.len());
        let mut total = 0u64;
        for &prime in &primes {
            // u32::MAX is the "no row" marker.
            offsets.push(
                u32::try_from(total)
                    .ok()
                    .filter(|&offset| offset != u32::MAX)
                    .ok_or_else(|| invalid("the n-gram memory rows do not fit a u32 index"))?,
            );
            total = total
                .checked_add(prime)
                .ok_or_else(|| invalid("the n-gram memory rows overflow"))?;
        }
        if total >= u64::from(u32::MAX) {
            return Err(invalid(format!(
                "{total} n-gram memory rows do not fit a u32 index"
            )));
        }
        if let Storage::Mapped { map, start } = &storage {
            // The tables (rows x width) and one accumulator per row, as f32.
            let total = total as usize;
            let expected = total
                .checked_mul(config.width)
                .and_then(|values| values.checked_add(total))
                .and_then(|floats| floats.checked_mul(4))
                .and_then(|bytes| bytes.checked_add(*start));
            if expected != Some(map.len()) {
                return Err(invalid(
                    "the n-gram memory file is not the size its header says",
                ));
            }
        }
        if primes != table_primes(&config) {
            return Err(mismatch());
        }
        Ok(Self {
            config,
            vocab_size,
            multipliers,
            primes,
            offsets,
            storage,
            pending: HashMap::new(),
        })
    }

    fn table_values(&self) -> usize {
        self.total_rows() * self.config.width
    }

    /// Value `index` of the flat tables.
    fn value(&self, index: usize) -> f32 {
        match &self.storage {
            Storage::Owned { tables, .. } => tables[index],
            Storage::Mapped { map, start } => {
                let at = start + 4 * index;
                f32::from_le_bytes(map[at..at + 4].try_into().unwrap())
            }
        }
    }

    fn owned(&mut self) -> Result<(&mut Vec<f32>, &mut Vec<f32>), NetworkError> {
        match &mut self.storage {
            Storage::Owned {
                tables,
                accumulators,
            } => Ok((tables, accumulators)),
            Storage::Mapped { .. } => Err(NetworkError::InvalidConfig(
                "a memory-mapped n-gram memory is read-only; load it to train".into(),
            )),
        }
    }

    pub fn config(&self) -> &NgramMemoryConfig {
        &self.config
    }

    /// The vocabulary the hash multipliers were drawn for.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// The size of each table, order-major then head.
    pub fn primes(&self) -> &[u64] {
        &self.primes
    }

    /// Rows of all tables together.
    pub fn total_rows(&self) -> usize {
        self.primes.iter().sum::<u64>() as usize
    }

    /// The global row of every table for each token of `ids`, `tables()` per
    /// token, order-major. `carry` holds the tokens before `ids` in the same
    /// sequence (its last `order - 1` are read); positions before both hash
    /// as `pad_id`. Replaces what `out` held.
    pub fn rows_for(&self, ids: &[u32], carry: &[u32], out: &mut Vec<u32>) {
        out.clear();
        let heads = self.config.heads;
        for t in 0..ids.len() {
            // Token `back` positions before t: ids, then the carry, then pad.
            let token = |back: usize| -> u64 {
                let id = if back <= t {
                    ids[t - back]
                } else {
                    let before = back - t;
                    carry
                        .len()
                        .checked_sub(before)
                        .map_or(self.config.pad_id, |at| carry[at])
                };
                u64::from(id)
            };
            for (o, &order) in self.config.orders.iter().enumerate() {
                let mix = (0..order)
                    .map(|back| token(back).wrapping_mul(self.multipliers[back]))
                    .fold(0, |mix, term| mix ^ term);
                for table in o * heads..(o + 1) * heads {
                    out.push(self.offsets[table] + (mix % self.primes[table]) as u32);
                }
            }
        }
    }

    /// [`rows_for`](Self::rows_for) over every sequence of `batch`, each from
    /// its own start, with `u32::MAX` (no row) for the padding.
    pub fn rows_for_batch(&self, batch: &TokenBatch, out: &mut Vec<u32>) {
        self.rows_for_batch_carried(batch, &vec![&[][..]; batch.batch()], out);
    }

    /// [`rows_for_batch`](Self::rows_for_batch) for the next chunk of each
    /// stream: `carry[s]` is stream `s`'s tokens before this chunk (its last
    /// `max order - 1` are enough).
    pub fn rows_for_batch_carried(&self, batch: &TokenBatch, carry: &[&[u32]], out: &mut Vec<u32>) {
        assert_eq!(carry.len(), batch.batch(), "one carry per sequence");
        out.clear();
        let mut sequence = Vec::new();
        let seq_len = batch.seq_len();
        for ((ids, &length), carry) in batch.ids().chunks(seq_len).zip(batch.lengths()).zip(carry) {
            self.rows_for(&ids[..length], carry, &mut sequence);
            out.extend_from_slice(&sequence);
            out.resize(
                out.len() + (seq_len - length) * self.config.tables(),
                u32::MAX,
            );
        }
    }

    /// The rows `rows` names, `[tokens, token_width]`; zeros for `u32::MAX`.
    pub fn gather(&self, rows: &[u32], out: &mut Matrix) {
        let width = self.config.width;
        *out = Matrix::new(rows.len() / self.config.tables(), self.config.token_width());
        for (slot, &row) in out.data.chunks_mut(width).zip(rows) {
            if row != u32::MAX {
                let start = row as usize * width;
                for (i, value) in slot.iter_mut().enumerate() {
                    *value = self.value(start + i);
                }
            }
        }
    }

    /// Adds `grad`, `dL/dm` as `[tokens, token_width]`, to the rows `rows`
    /// names, skipping `u32::MAX`.
    pub fn accumulate(&mut self, rows: &[u32], grad: &Matrix) -> Result<(), NetworkError> {
        self.owned()?;
        if grad.rows * self.config.tables() != rows.len() || grad.cols != self.config.token_width()
        {
            return Err(NetworkError::InvalidConfig(format!(
                "an n-gram memory gradient of [{}, {}] for {} rows",
                grad.rows,
                grad.cols,
                rows.len()
            )));
        }
        let width = self.config.width;
        for (slot, &row) in grad.data.chunks(width).zip(rows) {
            if row != u32::MAX {
                let sum = self.pending.entry(row).or_insert_with(|| vec![0.0; width]);
                sum.iter_mut().zip(slot).for_each(|(sum, g)| *sum += g);
            }
        }
        Ok(())
    }

    /// Abandon a failed update. A zero learning rate would still move Adagrad.
    pub fn discard_gradients(&mut self) {
        self.pending.clear();
    }

    /// Check the merged rows before committing the dense update too.
    pub fn gradients_finite(&self) -> bool {
        let Storage::Owned { accumulators, .. } = &self.storage else {
            return false;
        };
        self.pending.iter().all(|(&index, row)| {
            let square = row.iter().map(|x| x * x).sum::<f32>() / self.config.width as f32;
            accumulators
                .get(index as usize)
                .is_some_and(|acc| (acc + square).is_finite())
        })
    }

    /// Row-wise Adagrad over the rows touched since the last step:
    /// `acc += mean(g^2)`, `row -= learning_rate * g / (sqrt(acc) + eps)`.
    /// No weight decay. Clears the summed gradient.
    pub fn step(&mut self, learning_rate: f32) -> Result<(), NetworkError> {
        let width = self.config.width;
        let pending = std::mem::take(&mut self.pending);
        let (tables, accumulators) = self.owned()?;
        for (row, grad) in pending {
            let row = row as usize;
            accumulators[row] += grad.iter().map(|g| g * g).sum::<f32>() / width as f32;
            let scale = learning_rate / (accumulators[row].sqrt() + ADAGRAD_EPS);
            for (value, g) in tables[row * width..(row + 1) * width].iter_mut().zip(&grad) {
                *value -= scale * g;
            }
        }
        Ok(())
    }

    /// Writes the header, the tables and the accumulators.
    ///
    /// The bytes go to a temporary file beside `path` that then replaces it,
    /// so a file this memory (or another) maps is never cut short under it,
    /// and an interrupted save leaves the old file whole.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut name = path
            .file_name()
            .ok_or_else(|| invalid("an n-gram memory needs a file name to save to"))?
            .to_os_string();
        name.push(format!(".tmp{}", std::process::id()));
        let temporary = path.with_file_name(name);
        let written = self.write_to(&temporary);
        if written.is_err() {
            std::fs::remove_file(&temporary).ok();
            return written;
        }
        std::fs::rename(&temporary, path)
    }

    fn write_to(&self, path: &Path) -> io::Result<()> {
        let header = serde_json::to_vec(&Header {
            config: self.config.clone(),
            vocab_size: self.vocab_size,
            multipliers: self.multipliers.clone(),
            primes: self.primes.clone(),
        })?;
        let mut file = io::BufWriter::new(std::fs::File::create(path)?);
        file.write_all(MAGIC)?;
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(&header)?;
        match &self.storage {
            Storage::Owned {
                tables,
                accumulators,
            } => {
                for value in tables.iter().chain(accumulators) {
                    file.write_all(&value.to_le_bytes())?;
                }
            }
            Storage::Mapped { map, start } => file.write_all(&map[*start..])?,
        }
        file.into_inner()
            .map_err(io::IntoInnerError::into_error)?
            .sync_all()
    }

    /// Memory-maps a file [`save`](Self::save) wrote, read-only, for serving:
    /// accumulate and step refuse. [`load`](Self::load) resumes training.
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = std::fs::File::open(path)?;
        // SAFETY: the map is read-only; the file must not change while served.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        let (header, start) = Self::read_header(&map)?;
        let memory = Self::assemble(
            header.config,
            header.vocab_size,
            header.multipliers,
            header.primes,
            Storage::Mapped { map, start },
        )?;
        Ok(memory)
    }

    /// Reads a file [`save`](Self::save) wrote into memory, writable.
    pub fn load(path: &Path) -> io::Result<Self> {
        let opened = Self::open(path)?;
        let Storage::Mapped { map, start } = &opened.storage else {
            unreachable!("open maps the file")
        };
        // `open` checked the file holds every table and accumulator.
        let floats = |range: std::ops::Range<usize>| -> Vec<f32> {
            map[start + 4 * range.start..start + 4 * range.end]
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect()
        };
        let values = opened.table_values();
        let storage = Storage::Owned {
            tables: floats(0..values),
            accumulators: floats(values..values + opened.total_rows()),
        };
        Ok(Self { storage, ..opened })
    }

    /// The JSON header and the byte the tables start at.
    fn read_header(bytes: &[u8]) -> io::Result<(Header, usize)> {
        if bytes.len() < 16 || &bytes[..8] != MAGIC {
            return Err(invalid("not an n-gram memory file"));
        }
        let length = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        let end = length
            .checked_add(16)
            .ok_or_else(|| invalid("the n-gram memory header is cut short"))?;
        let json = bytes
            .get(16..end)
            .ok_or_else(|| invalid("the n-gram memory header is cut short"))?;
        let header: Header = serde_json::from_slice(json)?;
        header
            .config
            .validate(header.vocab_size)
            .map_err(|error| invalid(error.to_string()))?;
        Ok((header, end))
    }
}

/// `sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))`, Engram's signed square root.
/// `sign(0)` is 0, as `torch.sign`: a zero score gates at one half.
pub(crate) fn gate(score: f32) -> f32 {
    let sign = if score == 0.0 { 0.0 } else { score.signum() };
    sigmoid(sign * score.abs().max(1e-6).sqrt())
}

/// `d gate / d score`: zero where the magnitude is clamped.
pub(crate) fn gate_slope(score: f32, gate: f32) -> f32 {
    if score.abs() > 1e-6 {
        gate * (1.0 - gate) / (2.0 * score.abs().sqrt())
    } else {
        0.0
    }
}

/// One fusion point: `h + a * (W_V m + b_V)` with
/// `a = gate(<norm_q(h), norm_k(W_K m + b_K)> / sqrt(d_model))`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct MemoryFusion {
    pub key: Linear,
    pub key_bias: Param,
    pub value: Linear,
    pub value_bias: Param,
    pub query_norm: RmsNorm,
    pub key_norm: RmsNorm,
}

/// What [`MemoryFusion::backward`] needs.
#[derive(Clone, Debug)]
pub(crate) struct FusionCache {
    hidden: Matrix,
    memory: Matrix,
    key: Matrix,
    value: Matrix,
    query_normed: Matrix,
    key_normed: Matrix,
    scores: Vec<f32>,
    gates: Vec<f32>,
}

impl MemoryFusion {
    /// `W` and `b` uniform in `+-1/sqrt(in)`, as `nn.Linear`; unit gains.
    pub(crate) fn new(d_model: usize, token_width: usize, eps: f32, rng: &mut StdRng) -> Self {
        let bound = 1.0 / (token_width as f32).sqrt();
        let mut uniform = |rows: usize, cols: usize| {
            Param::new(Matrix::from_vec(
                rows,
                cols,
                (0..rows * cols)
                    .map(|_| rng.gen_range(-bound..bound))
                    .collect(),
            ))
        };
        let key = Linear {
            weight: uniform(d_model, token_width),
            lora: None,
        };
        let key_bias = uniform(1, d_model);
        let value = Linear {
            weight: uniform(d_model, token_width),
            lora: None,
        };
        let value_bias = uniform(1, d_model);
        Self {
            key,
            key_bias,
            value,
            value_bias,
            query_norm: RmsNorm::new(d_model, eps),
            key_norm: RmsNorm::new(d_model, eps),
        }
    }

    pub fn num_parameters(&self) -> usize {
        2 * (self.key.weight.len() + self.key_bias.len()) + 2 * self.query_norm.weight.len()
    }

    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        vec![
            &mut self.key.weight,
            &mut self.key_bias,
            &mut self.value.weight,
            &mut self.value_bias,
            &mut self.query_norm.weight,
            &mut self.key_norm.weight,
        ]
    }

    /// Fuses `memory` (`[tokens, token_width]`) into `hidden`.
    pub(crate) fn forward(&self, hidden: &Matrix, memory: &Matrix) -> (Matrix, FusionCache) {
        let with_bias = |mut out: Matrix, bias: &Param| {
            for row in out.data.chunks_mut(bias.value.cols) {
                row.iter_mut()
                    .zip(&bias.value.data)
                    .for_each(|(x, b)| *x += b);
            }
            out
        };
        let key = with_bias(self.key.forward(memory), &self.key_bias);
        let value = with_bias(self.value.forward(memory), &self.value_bias);
        let query_normed = self.query_norm.forward(hidden);
        let key_normed = self.key_norm.forward(&key);
        let scale = 1.0 / (hidden.cols as f32).sqrt();
        let mut output = hidden.clone();
        let (mut scores, mut gates) = (
            Vec::with_capacity(hidden.rows),
            Vec::with_capacity(hidden.rows),
        );
        for row in 0..hidden.rows {
            let score = crate::matrix::dot(query_normed.row(row), key_normed.row(row)) * scale;
            let a = gate(score);
            output
                .row_mut(row)
                .iter_mut()
                .zip(value.row(row))
                .for_each(|(h, v)| *h += a * v);
            scores.push(score);
            gates.push(a);
        }
        let cache = FusionCache {
            hidden: hidden.clone(),
            memory: memory.clone(),
            key,
            value,
            query_normed,
            key_normed,
            scores,
            gates,
        };
        (output, cache)
    }

    /// Accumulates the fusion's gradients; returns `dL/dhidden` and `dL/dmemory`.
    pub(crate) fn backward(
        &mut self,
        cache: &FusionCache,
        grad_output: &Matrix,
    ) -> (Matrix, Matrix) {
        let scale = 1.0 / (grad_output.cols as f32).sqrt();
        let mut grad_value = grad_output.clone();
        let mut grad_query_normed = Matrix::new(grad_output.rows, grad_output.cols);
        let mut grad_key_normed = Matrix::new(grad_output.rows, grad_output.cols);
        for row in 0..grad_output.rows {
            let a = cache.gates[row];
            let grad_gate = crate::matrix::dot(grad_output.row(row), cache.value.row(row));
            let grad_score = grad_gate * gate_slope(cache.scores[row], a) * scale;
            grad_value.row_mut(row).iter_mut().for_each(|g| *g *= a);
            grad_query_normed
                .row_mut(row)
                .iter_mut()
                .zip(cache.key_normed.row(row))
                .for_each(|(g, k)| *g = grad_score * k);
            grad_key_normed
                .row_mut(row)
                .iter_mut()
                .zip(cache.query_normed.row(row))
                .for_each(|(g, q)| *g = grad_score * q);
        }
        let mut grad_hidden = self.query_norm.backward(&cache.hidden, &grad_query_normed);
        grad_hidden
            .data
            .iter_mut()
            .zip(&grad_output.data)
            .for_each(|(g, out)| *g += out);
        let grad_key = self.key_norm.backward(&cache.key, &grad_key_normed);
        let add_bias = |bias: &mut Param, grad: &Matrix| {
            if !bias.is_frozen() {
                for row in grad.data.chunks(grad.cols) {
                    bias.grad
                        .data
                        .iter_mut()
                        .zip(row)
                        .for_each(|(b, g)| *b += g);
                }
            }
        };
        add_bias(&mut self.value_bias, &grad_value);
        add_bias(&mut self.key_bias, &grad_key);
        let mut grad_memory = self.value.backward(&cache.memory, &grad_value);
        let from_key = self.key.backward(&cache.memory, &grad_key);
        grad_memory
            .data
            .iter_mut()
            .zip(&from_key.data)
            .for_each(|(g, k)| *g += k);
        (grad_hidden, grad_memory)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small() -> NgramMemoryConfig {
        NgramMemoryConfig {
            orders: vec![2, 3],
            heads: 4,
            rows: 1000,
            width: 4,
            pad_id: 0,
            seed: 7,
            fuse_before: vec![1],
        }
    }

    fn memory() -> NgramMemory {
        NgramMemory::new(small(), 50).unwrap()
    }

    fn table_snapshot(memory: &NgramMemory) -> Vec<f32> {
        let mut out = Matrix::new(0, 0);
        let all: Vec<u32> = (0..memory.total_rows() as u32).collect();
        // One "token" per table row set: pad to a whole number of tokens.
        let tables = memory.config.tables();
        let mut rows = all.clone();
        rows.resize(all.len().div_ceil(tables) * tables, u32::MAX);
        memory.gather(&rows, &mut out);
        out.data
    }

    #[test]
    fn the_hash_is_pinned() {
        let memory = memory();
        let ids = [5u32, 9, 2];
        let mut rows = Vec::new();
        memory.rows_for(&ids, &[], &mut rows);
        assert_eq!(rows.len(), 3 * 8);
        // The formula, independently: position 2, order 3, head 1.
        let m = &memory.multipliers;
        let mix = (2u64 * m[0]) ^ (9 * m[1]) ^ (5 * m[2]);
        assert_eq!(
            u64::from(rows[2 * 8 + 4 + 1]),
            u64::from(memory.offsets[5]) + mix % memory.primes[5]
        );
        assert!(m.iter().all(|&m| m % 2 == 1 && m <= u64::MAX / 50));
        // Pinned: a change to the seed draw or the hash moves these.
        assert_eq!(rows, PINNED_ROWS);
    }

    const PINNED_ROWS: [u32; 24] = [
        33, 1849, 2084, 3986, 4519, 5158, 6489, 7309, 760, 1999, 2563, 3303, 4992, 6033, 6423,
        7628, 902, 1972, 2168, 3614, 4124, 5108, 6803, 7363,
    ];

    #[test]
    fn heads_disagree() {
        let memory = NgramMemory::new(small(), 64).unwrap();
        let mut seen: HashMap<u32, (u32, u32)> = HashMap::new();
        let mut rows = Vec::new();
        let mut collision = None;
        'search: for a in 0..64 {
            for b in 0..64 {
                memory.rows_for(&[a, b], &[], &mut rows);
                // The order-2 rows of the second token, heads 0 to 3.
                if let Some(&first) = seen.get(&rows[8]) {
                    collision = Some((first, (a, b)));
                    break 'search;
                }
                seen.insert(rows[8], (a, b));
            }
        }
        let ((a, b), (c, d)) = collision.expect("4096 bigrams share a row of 1009");
        let mut other = Vec::new();
        memory.rows_for(&[a, b], &[], &mut rows);
        memory.rows_for(&[c, d], &[], &mut other);
        assert_eq!(rows[8], other[8]);
        for head in 1..4 {
            assert_ne!(rows[8 + head], other[8 + head], "head {head}");
        }
    }

    #[test]
    fn the_primes_are_distinct_and_at_least_rows() {
        assert_eq!(
            memory().primes(),
            [1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049]
        );
        let production = table_primes(&NgramMemoryConfig::default());
        assert_eq!(production.len(), 8);
        assert!(production[0] >= 3_906_250);
        assert!(production.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(production.iter().all(|&p| is_prime(p)));
        // Nothing between the size asked for and the first prime is prime.
        assert!((3_906_250..production[0]).all(|n| !is_prime(n)));
    }

    #[test]
    fn positions_before_the_stream_hash_pad_id() {
        let memory = memory();
        let pad = memory.config.pad_id;
        let (mut short, mut padded, mut carried, mut full) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        memory.rows_for(&[7, 3], &[], &mut short);
        memory.rows_for(&[pad, pad, 7, 3], &[], &mut padded);
        assert_eq!(short, padded[16..]);
        // A carry stands in for the tokens before.
        memory.rows_for(&[3], &[11, 7], &mut carried);
        memory.rows_for(&[11, 7, 3], &[], &mut full);
        assert_eq!(carried, full[16..]);
        // A short carry is padded in front.
        memory.rows_for(&[3], &[7], &mut carried);
        assert_eq!(carried, short[8..]);
    }

    #[test]
    fn sparse_collisions_merge_before_adagrad_and_discard_does_not_step() {
        let mut mem = memory();
        let before = table_snapshot(&mem);
        let mut rows = vec![u32::MAX; mem.config.tables()];
        rows[0] = 0;
        rows[1] = 0;
        let width = mem.config.width;
        let grad = Matrix::from_vec(
            1,
            mem.config.token_width(),
            vec![1.; mem.config.token_width()],
        );
        mem.accumulate(&rows, &grad).unwrap();
        mem.discard_gradients();
        mem.step(1.).unwrap();
        assert_eq!(table_snapshot(&mem), before);
        mem.accumulate(&rows, &grad).unwrap();
        mem.accumulate(&rows, &grad).unwrap();
        assert!(mem.gradients_finite());
        mem.step(0.1).unwrap();
        let after = table_snapshot(&mem);
        assert_eq!(before[width..], after[width..]);
        let Storage::Owned { accumulators, .. } = &mem.storage else {
            unreachable!()
        };
        assert_eq!(accumulators[0], 16.);
        assert!(accumulators[1..].iter().all(|&acc| acc == 0.));
        mem.accumulate(&rows, &grad).unwrap();
        mem.step(0.).unwrap();
        let Storage::Owned { accumulators, .. } = &mem.storage else {
            unreachable!()
        };
        assert_eq!(accumulators[0], 20.);
        assert_eq!(table_snapshot(&mem), after);
    }

    #[test]
    fn adagrad_touches_only_read_rows() {
        let mut memory = memory();
        let before = table_snapshot(&memory);
        let mut rows = Vec::new();
        memory.rows_for(&[4, 4, 8], &[], &mut rows);
        rows[3] = u32::MAX;
        let width = memory.config.token_width();
        let grad = Matrix::from_vec(
            3,
            width,
            (0..3 * width).map(|i| (i as f32 * 0.37).sin()).collect(),
        );
        memory.accumulate(&rows, &grad).unwrap();
        memory.step(0.1).unwrap();
        let after = table_snapshot(&memory);
        let w = memory.config.width;
        let read: std::collections::HashSet<u32> =
            rows.iter().copied().filter(|&r| r != u32::MAX).collect();
        for row in 0..memory.total_rows() {
            let changed = before[row * w..(row + 1) * w] != after[row * w..(row + 1) * w];
            assert_eq!(changed, read.contains(&(row as u32)), "row {row}");
        }
        let Storage::Owned { accumulators, .. } = &memory.storage else {
            unreachable!()
        };
        for (row, &acc) in accumulators.iter().enumerate() {
            assert_eq!(
                acc != 0.0,
                read.contains(&(row as u32)),
                "accumulator {row}"
            );
        }
        // A row read once: one Adagrad step from zero.
        let (token, slot) = (2, 7);
        let row = rows[token * 8 + slot] as usize;
        assert_eq!(rows.iter().filter(|&&r| r as usize == row).count(), 1);
        let g = &grad.row(token)[slot * w..(slot + 1) * w];
        let acc = g.iter().map(|g| g * g).sum::<f32>() / w as f32;
        assert!((accumulators[row] - acc).abs() < 1e-6);
        for (i, &g) in g.iter().enumerate() {
            let expected = before[row * w + i] - 0.1 * g / (acc.sqrt() + ADAGRAD_EPS);
            assert!((after[row * w + i] - expected).abs() < 1e-5);
        }
        // The gradient was spent.
        memory.step(0.1).unwrap();
        assert_eq!(table_snapshot(&memory), after);
    }

    #[test]
    fn save_and_open_round_trip() {
        let directory = std::env::temp_dir().join(format!("ngram_memory_{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("memory.ngram");

        let mut memory = memory();
        let mut rows = Vec::new();
        memory.rows_for(&[1, 2, 3, 4], &[], &mut rows);
        let grad = Matrix::from_vec(4, 32, (0..128).map(|i| i as f32 / 64.0 - 1.0).collect());
        memory.accumulate(&rows, &grad).unwrap();
        memory.step(0.05).unwrap();
        memory.save(&path).unwrap();

        let opened = NgramMemory::open(&path).unwrap();
        assert!(matches!(opened.storage, Storage::Mapped { .. }));
        assert_eq!(
            (opened.primes(), &opened.multipliers),
            (memory.primes(), &memory.multipliers)
        );
        assert_eq!(table_snapshot(&opened), table_snapshot(&memory));
        let mut opened = opened;
        assert!(opened.accumulate(&rows, &grad).is_err());
        assert!(opened.step(0.05).is_err());
        // Saving the mapped copy writes the same bytes.
        let copy = directory.join("copy.ngram");
        opened.save(&copy).unwrap();
        assert_eq!(std::fs::read(&copy).unwrap(), std::fs::read(&path).unwrap());

        // A loaded copy resumes training as the original does: the
        // accumulators came along.
        let mut loaded = NgramMemory::load(&path).unwrap();
        for memory in [&mut memory, &mut loaded] {
            memory.accumulate(&rows, &grad).unwrap();
            memory.step(0.05).unwrap();
        }
        assert_eq!(table_snapshot(&loaded), table_snapshot(&memory));

        std::fs::write(&copy, b"RBNGM001garbage").unwrap();
        assert!(NgramMemory::open(&copy).is_err());
        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn the_gate_takes_the_signed_square_root() {
        assert_eq!(gate(0.25), sigmoid(0.5));
        assert_eq!(gate(-0.25), sigmoid(-0.5));
        assert_eq!(gate(4.0), sigmoid(2.0));
        assert_eq!(gate(0.0), 0.5);
        // Below 1e-6 the magnitude is clamped, the sign kept.
        assert_eq!(gate(1e-9), sigmoid(1e-3));
        assert_eq!(gate(-1e-9), sigmoid(-1e-3));

        // And the fusion applies it to the scaled score, token by token.
        let mut rng = StdRng::seed_from_u64(3);
        let fusion = MemoryFusion::new(8, 6, 1e-6, &mut rng);
        let hidden = Matrix::from_vec(2, 8, (0..16).map(|i| (i as f32 * 0.7).cos()).collect());
        let memory = Matrix::from_vec(2, 6, (0..12).map(|i| (i as f32 * 1.3).sin()).collect());
        let (output, _) = fusion.forward(&hidden, &memory);
        let mut key = fusion.key.forward(&memory);
        let mut value = fusion.value.forward(&memory);
        for row in 0..2 {
            for (k, b) in key.row_mut(row).iter_mut().zip(&fusion.key_bias.value.data) {
                *k += b;
            }
            for (v, b) in value
                .row_mut(row)
                .iter_mut()
                .zip(&fusion.value_bias.value.data)
            {
                *v += b;
            }
        }
        let (q, k) = (
            fusion.query_norm.forward(&hidden),
            fusion.key_norm.forward(&key),
        );
        for row in 0..2 {
            let score = crate::matrix::dot(q.row(row), k.row(row)) / 8f32.sqrt();
            let a = sigmoid(score.signum() * score.abs().sqrt());
            for col in 0..8 {
                let expected = hidden.row(row)[col] + a * value.row(row)[col];
                assert!((output.row(row)[col] - expected).abs() < 1e-6);
            }
        }
    }

    /// A saved `memory()` with its JSON header changed by `edit`.
    fn crafted(name: &str, edit: impl FnOnce(&mut serde_json::Value)) -> io::Result<NgramMemory> {
        let directory = std::env::temp_dir().join(format!("ngram_crafted_{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join(name);
        memory().save(&path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let length = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        let mut header: serde_json::Value =
            serde_json::from_slice(&bytes[16..16 + length]).unwrap();
        edit(&mut header);
        let header = serde_json::to_vec(&header).unwrap();
        let mut file = MAGIC.to_vec();
        file.extend((header.len() as u64).to_le_bytes());
        file.extend(&header);
        file.extend(&bytes[16 + length..]);
        std::fs::write(&path, file).unwrap();
        let opened = NgramMemory::open(&path);
        std::fs::remove_file(&path).ok();
        opened
    }

    #[test]
    fn a_crafted_memory_header_is_refused_without_a_panic() {
        assert!(crafted("plain.ngram", |_| {}).is_ok());
        // Primes that are not the config's: other sizes, a zero, a swap.
        let primes = memory().primes().to_vec();
        for (name, edit) in [("zero", 0usize), ("other", 1), ("swapped", 2)] {
            let mut changed = primes.clone();
            match edit {
                0 => changed[0] = 0,
                1 => changed[3] += 2,
                _ => changed.swap(0, 1),
            }
            let result = crafted(&format!("{name}.ngram"), |header| {
                header["primes"] = serde_json::json!(changed);
            });
            assert!(result.is_err(), "{name} primes must be refused");
        }
        // An even multiplier, and one past the bound that keeps id * M in u64.
        let result = crafted("even.ngram", |header| {
            let first = header["multipliers"][0].as_u64().unwrap();
            header["multipliers"][0] = serde_json::json!(first + 1);
        });
        assert!(result.is_err(), "an even multiplier must be refused");
        let result = crafted("big.ngram", |header| {
            header["multipliers"][0] = serde_json::json!(u64::MAX);
        });
        assert!(
            result.is_err(),
            "a multiplier past the bound must be refused"
        );
        // Rows whose total overflows.
        let result = crafted("rows.ngram", |header| {
            header["config"]["rows"] = serde_json::json!(u64::MAX / 2);
        });
        assert!(result.is_err());
    }

    #[test]
    fn a_header_asking_for_billions_of_tables_is_refused_cheaply() {
        // orders [1], 2^31 heads of 1 row: under u32::MAX rows, so only a cap
        // on the tables (or comparing the header's own prime list first)
        // keeps `table_primes` from collecting 2^31 primes into 16 GiB.
        let result = crafted("tables.ngram", |header| {
            header["config"]["orders"] = serde_json::json!([1]);
            header["config"]["heads"] = serde_json::json!(1u64 << 31);
            header["config"]["rows"] = serde_json::json!(1);
        });
        assert!(result.is_err());
        // Within the caps, a prime list of the wrong length is refused before
        // the primes are searched, and so is a file too short for the tables.
        let result = crafted("count.ngram", |header| {
            header["config"]["heads"] = serde_json::json!(64);
        });
        assert!(result.is_err());
        let result = crafted("short.ngram", |header| {
            header["config"]["rows"] = serde_json::json!(100_000_000);
        });
        assert!(result.is_err());
    }

    #[test]
    fn a_width_or_head_count_past_its_cap_is_refused() {
        for config in [
            NgramMemoryConfig {
                width: usize::MAX / 2 + 1,
                ..small()
            },
            NgramMemoryConfig {
                heads: 1 << 20,
                rows: 1,
                ..small()
            },
            NgramMemoryConfig {
                orders: vec![2; 4096],
                heads: 1,
                rows: 1,
                ..small()
            },
        ] {
            assert!(
                config.validate(50).is_err(),
                "{:?}",
                (config.heads, config.width)
            );
            // Never panics, even unvalidated.
            let _ = config.token_width();
        }
    }

    #[test]
    fn a_header_length_past_the_end_is_refused() {
        let mut bytes = MAGIC.to_vec();
        bytes.extend(u64::MAX.to_le_bytes());
        bytes.extend(b"{}");
        assert!(NgramMemory::read_header(&bytes).is_err());
    }

    #[test]
    fn a_config_whose_rows_overflow_a_u32_index_is_refused() {
        let config = NgramMemoryConfig {
            rows: u32::MAX as usize / 4,
            ..small()
        };
        assert!(config.validate(50).is_err());
    }

    #[test]
    fn saving_over_the_mapped_file_keeps_it_whole() {
        let directory =
            std::env::temp_dir().join(format!("ngram_overwrite_{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("memory.ngram");
        let memory = memory();
        memory.save(&path).unwrap();
        let before = std::fs::read(&path).unwrap();
        let opened = NgramMemory::open(&path).unwrap();
        // The tables come from the map being replaced.
        opened.save(&path).unwrap();
        assert_eq!(table_snapshot(&opened), table_snapshot(&memory));
        assert_eq!(std::fs::read(&path).unwrap(), before);
        let leftovers: Vec<_> = std::fs::read_dir(&directory).unwrap().collect();
        assert_eq!(leftovers.len(), 1, "no temporary file stays behind");
        std::fs::remove_dir_all(&directory).unwrap();
    }
}
