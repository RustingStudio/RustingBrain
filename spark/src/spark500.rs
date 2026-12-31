//! Shared SparkV1.2 500M training configuration and fragment batching.
#[cfg(test)]
use rusting_brain::TokenBatch;
use rusting_brain::{
    ExitedRows, GateForm, LoopConfig, MixerKind::*, MlaConfig, MorConfig, MtpConfig,
    NgramMemoryConfig, TransformerConfig, gated_delta::GatedDeltaConfig,
};

pub const CORE_PARAMS: usize = 496_790_600;
pub const LOOKUP_VALUES: usize = 300_004_992;

pub const MTP_PARAMS: usize = 22_615_040;
pub const MTP_WEIGHT: f32 = 0.1;

/// Select a dense 500M training architecture. Keep the original the default.
#[derive(Clone, Copy, Debug, PartialEq, clap::ValueEnum)]
pub enum Layout {
    /// Original SparkV1.2 with GDN, attention, MLA and MoR.
    Spark,
    /// Experimental 16-block full attention, width 1536.
    Gqa16,
    /// Experimental 12-block full attention, width 2048.
    Gqa12,
    /// Experimental 10-block full attention, width 2560.
    Gqa10,
    /// Experimental 12-block network with two GDN layers, width 2048.
    Hybrid12,
}

impl Layout {
    /// Expected active and total parameter count, excluding the separate
    /// sparse lookup table. Each layout has its own checkpoint contract.
    pub fn core_params(self) -> usize {
        match self {
            Self::Spark => CORE_PARAMS,
            Self::Gqa16 => 497_874_432,
            Self::Gqa12 => 500_238_336,
            Self::Gqa10 => 502_080_000,
            Self::Hybrid12 => 504_858_944,
        }
    }

    pub fn config(self) -> rusting_brain::TransformerConfig {
        use rusting_brain::MixerKind::{Attention, GatedDelta};
        let mut c = crate::spark500::config();
        let (layers, inner, ff) = match self {
            Self::Spark => return c,
            Self::Gqa16 => (16, 1536, 5120),
            Self::Gqa12 | Self::Hybrid12 => (12, 2048, 4608),
            Self::Gqa10 => (10, 2560, 3840),
        };
        c.d_model = inner;
        c.n_layers = layers;
        c.d_ff = ff;
        c.n_heads = inner / c.head_dim;
        c.n_kv_heads = c.n_heads / 4;
        c.looping = None;
        c.mor = None;
        c.mla = None;
        c.mixers = vec![Attention; layers];
        // Retain full causal visibility on the 2K workload, and global
        // access beyond 2K without relying on a separate MLA layer.
        c.attention_window = None;
        c.ngram_memory.as_mut().unwrap().fuse_before = vec![2, layers / 2];
        if self == Self::Hybrid12 {
            c.gated_delta.as_mut().unwrap().n_heads = inner / 128;
            c.mixers[2] = GatedDelta;
            c.mixers[8] = GatedDelta;
        } else {
            c.gated_delta = None;
        }
        c
    }
}
#[test]
fn active_parameter_budget() {
    assert_eq!(Layout::Spark.config(), config());
    for x in [
        Layout::Gqa16,
        Layout::Gqa12,
        Layout::Gqa10,
        Layout::Hybrid12,
    ] {
        let c = x.config();
        c.validate().unwrap();
        let n = c.parameter_counts();
        assert_eq!(n.total, x.core_params());
        assert!(n.active == n.total && (495_000_000..=510_000_000).contains(&n.total));
        assert_eq!(c.schedule().len(), c.n_layers);
        assert_eq!(c.vocab_size, config().vocab_size);
        assert_eq!(c.max_seq_len, config().max_seq_len);
        let mem = c.ngram_memory.unwrap();
        assert_eq!(mem.fuse_before.len(), 2);
        // The table sizes are rounded to distinct primes. Only fusion
        // positions change, so the lookup counts and seeds must match.
        let mut reference = config().ngram_memory.unwrap();
        reference.fuse_before.clone_from(&mem.fuse_before);
        assert_eq!(mem, reference);
    }
}

/// Depth one predicts t+2, conditioned on the next token and the trunk.
/// The optional second depth shares the full head. A zero depth removes it.
pub fn with_mtp(depth: usize) -> TransformerConfig {
    let mut c = config();
    if depth > 0 {
        c.mtp = Some(MtpConfig::new(depth, Attention, MTP_WEIGHT));
    }
    c
}

#[test]
fn shared_prediction_head() {
    for depth in 0..=2 {
        let c = with_mtp(depth);
        c.validate().unwrap();
        let extra = if depth == 0 { 0 } else { MTP_PARAMS };
        assert_eq!(c.parameter_counts().total, CORE_PARAMS + extra);
        assert_eq!(c.mtp.as_ref().map(|h| h.depth).unwrap_or(0), depth);
        let mut trunk = c;
        trunk.mtp = None;
        assert_eq!(trunk, config());
    }
}

/// The spark12 Cargo feature enables a direct mandatory first pass.
pub fn config() -> TransformerConfig {
    let mut c = TransformerConfig::default();
    let mut g = GatedDeltaConfig::default();
    g.n_heads = 10;
    g.key_dim = 64;
    g.value_dim = 128;
    g.gate_rank = 32;
    c.gated_delta = Some(g);
    c.d_model = 1280;
    c.d_ff = 3968;
    c.vocab_size = 16_384;
    c.tie_embeddings = true;
    c.n_layers = 24;
    c.mixers = vec![
        GatedDelta, Attention, Mla, GatedDelta, Attention, GatedDelta, Mla, Attention, GatedDelta,
        Mla, GatedDelta, Attention, GatedDelta, Attention, Mla, GatedDelta, Attention, GatedDelta,
        Attention, Mla, GatedDelta, Attention, GatedDelta, Mla,
    ];
    c.n_heads = 20;
    c.n_kv_heads = 5;
    c.head_dim = 64;
    c.attention_window = Some(2048);
    c.max_seq_len = 65_536;
    c.rope_base = 500_000.;
    c.mla = Some(MlaConfig::new(10, 64, 64, 128, 320));
    c.moe_layers = vec![];
    c.looping = Some(LoopConfig {
        start: 10,
        len: 4,
        count: 2,
    });
    c.mor = Some(MorConfig {
        shares: vec![0.5],
        threshold_momentum: 0.99,
        aux_weight: 0.,
        alpha: 0.1,
        exited: ExitedRows::Visible,
        gate: GateForm::Plain,
    });
    c.ngram_memory = Some(NgramMemoryConfig {
        orders: vec![2, 3],
        heads: 4,
        rows: 2_343_750,
        width: 16,
        pad_id: 16_379,
        seed: 0,
        fuse_before: vec![2, 10],
    });
    c
}

#[test]
fn architecture_contract() {
    let c = config();
    c.validate().unwrap();
    let counts = c.parameter_counts();
    assert_eq!((counts.total, counts.active), (CORE_PARAMS, CORE_PARAMS));
    assert_eq!(c.attention_window, Some(2048));
    let global: Vec<_> = c
        .mixers
        .iter()
        .enumerate()
        .filter_map(|(i, m)| (*m == Mla).then_some(i))
        .collect();
    assert_eq!(global, [2, 6, 9, 14, 19, 23]);
    assert_eq!(
        c.schedule(),
        [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
            20, 21, 22, 23
        ]
    );
    let spec = c.ngram_memory.unwrap();
    assert_eq!(spec.fuse_before, [2, 10]);
    let width = spec.width;
    let memory = rusting_brain::NgramMemory::new(spec, c.vocab_size).unwrap();
    assert_eq!(memory.total_rows() * width, LOOKUP_VALUES);
}

#[derive(Clone, Copy, PartialEq, Debug, clap::ValueEnum)]
pub enum Execution {
    /// One fragment per forward, recompute all blocks.
    Serial,
    /// Keep fragment order and cache more activations for shorter inputs.
    Adaptive,
    /// Group nearby lengths within one update and use adaptive checkpointing.
    Grouped,
}

/// Keep each fragment in its own sequence. A batch pays for its longest
/// sequence on every row, so trade padding against the cost of a new launch.
pub fn groups(docs: &[Vec<u32>], mode: Execution) -> Vec<Vec<&[u32]>> {
    groups_with_limit(docs, mode, 1536)
}

/// Keep the same cost function and fragment order with a tunable row cap.
/// An individual fragment is never split to satisfy the grouping limit.
pub fn groups_with_limit(docs: &[Vec<u32>], mode: Execution, max_rows: usize) -> Vec<Vec<&[u32]>> {
    groups_with_overhead(docs, mode, max_rows, DEFAULT_GROUP_OVERHEAD)
}

pub(crate) const DEFAULT_GROUP_OVERHEAD: usize = 145;

/// Minimize padded rows plus the per-group overhead in equivalent rows.
/// The row cap still takes precedence, except for an indivisible fragment.
pub(crate) fn groups_with_overhead(
    docs: &[Vec<u32>],
    mode: Execution,
    max_rows: usize,
    overhead: usize,
) -> Vec<Vec<&[u32]>> {
    let mut seq: Vec<_> = docs
        .iter()
        .filter(|x| x.len() > 1)
        .map(Vec::as_slice)
        .collect();
    if mode != Execution::Grouped {
        return seq.into_iter().map(|x| vec![x]).collect();
    }
    seq.sort_by_key(|x| std::cmp::Reverse(x.len()));
    let n = seq.len();
    let mut cost = vec![0; n + 1];
    let mut next = vec![0; n];
    for i in (0..n).rev() {
        let width = seq[i].len();
        let limit = (max_rows / width).max(1).min(n - i);
        let (price, j) = (i + 1..=i + limit)
            .map(|j| (overhead + width * (j - i) + cost[j], j))
            .min()
            .unwrap();
        cost[i] = price;
        next[i] = j;
    }
    let mut result = vec![];
    let mut i = 0;
    while i < n {
        result.push(seq[i..next[i]].to_vec());
        i = next[i];
    }
    result
}

/// Long sequences keep the original recomputation policy.
pub fn checkpoint_count(mode: Execution, rows: usize) -> usize {
    if mode == Execution::Serial {
        return 24;
    }
    match rows {
        0..=896 => 0,
        897..=1152 => 4,
        1153..=1536 => 9,
        1537..=2048 => 14,
        _ => 24,
    }
}

#[test]
fn grouping_matches_exhaustive_partitions_and_preserves_targets() {
    // All cuts of a small ragged workload, including equal widths and
    // an indivisible oversized fragment. Distinct content pins stable order.
    let docs: Vec<_> = [12, 2, 9, 1, 6, 9, 17, 5, 0, 3]
        .into_iter()
        .enumerate()
        .map(|(i, n)| vec![i as u32; n])
        .collect();
    let mut expected: Vec<_> = docs
        .iter()
        .filter(|x| x.len() > 1)
        .map(Vec::as_slice)
        .collect();
    expected.sort_by_key(|x| std::cmp::Reverse(x.len()));
    let targets = expected.iter().map(|x| x.len() - 1).sum::<usize>();
    for cap in [1, 9, 16, 19, 45, 128] {
        for overhead in [0, 1, 5, 11, 145, 320, 8192] {
            let actual = groups_with_overhead(&docs, Execution::Grouped, cap, overhead);
            let mut used = 0;
            let mut cost = 0;
            for batch in &actual {
                let b = TokenBatch::new(batch).unwrap();
                assert!(b.rows() <= cap || batch.len() == 1);
                used += b.predicted();
                cost += b.rows() + overhead;
            }
            assert_eq!(used, targets);
            assert_eq!(actual.concat(), expected);
            let best = (0..1 << (expected.len() - 1))
                .filter_map(|cuts| {
                    let (mut begin, mut price) = (0, 0);
                    for i in 0..expected.len() {
                        if i + 1 == expected.len() || cuts & (1 << i) != 0 {
                            let rows = (i + 1 - begin) * expected[begin].len();
                            if i != begin && rows > cap {
                                return None;
                            }
                            price += rows + overhead;
                            begin = i + 1;
                        }
                    }
                    Some(price)
                })
                .min()
                .unwrap();
            assert_eq!(cost, best);
        }
    }
}

#[test]
fn preserve_fragment_boundaries() {
    // Every fragment has a distinct marker, including two with equal lengths.
    let docs: Vec<_> = [2, 1, 21, 255, 257, 21, 2048, 3, 900, 896, 16, 1537]
        .into_iter()
        .enumerate()
        .map(|(i, n)| vec![i as u32; n])
        .collect();
    for mode in [Execution::Serial, Execution::Adaptive, Execution::Grouped] {
        let batches = groups(&docs, mode);
        let mut seen = Vec::new();
        let mut count = 0;
        for sequences in &batches {
            let b = TokenBatch::new(sequences).unwrap();
            assert!(b.rows() <= 1536 || b.batch() == 1);
            count += b.predicted();
            for (padded, &length) in b.ids().chunks(b.seq_len()).zip(b.lengths()) {
                let id = padded[0] as usize;
                assert_eq!(&padded[..length], docs[id]);
                seen.push(id);
            }
        }
        if mode == Execution::Grouped {
            assert!(batches.len() < seen.len());
            seen.sort_unstable();
        } else {
            assert_eq!(batches.len(), seen.len());
        }
        assert_eq!(
            seen,
            (0..docs.len())
                .filter(|&i| docs[i].len() > 1)
                .collect::<Vec<_>>()
        );
        assert_eq!(count, docs.iter().map(|d| d.len() - 1).sum::<usize>());
    }
}

#[test]
fn long_windows_keep_original_memory_policy() {
    for mode in [Execution::Serial, Execution::Adaptive, Execution::Grouped] {
        for width in [4096, 8192] {
            let docs = vec![vec![1; width]; 16_384 / width];
            let batches = groups(&docs, mode);
            assert_eq!(batches.len(), docs.len());
            assert_eq!(checkpoint_count(mode, width), 24);
        }
    }
    for i in 1..=2048 {
        assert_eq!(checkpoint_count(Execution::Serial, i), 24);
        assert!(
            checkpoint_count(Execution::Adaptive, i)
                <= checkpoint_count(Execution::Adaptive, i + 1)
        );
    }
}
