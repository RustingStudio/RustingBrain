//! The real trainer and the synthetic probe share one global optimizer update.
use crate::{
    spark500::{DEFAULT_GROUP_OVERHEAD, Execution, checkpoint_count, groups_with_overhead},
    training::{self, gather_memory},
};
use anyhow::{Result, ensure};
use rusting_brain::{NgramMemory, TokenBatch, TransformerLm};

pub const BATCH: usize = 16384;
pub const TOTAL: usize = 244141;
pub const BRIDGE: usize = 1000;

pub fn rate(step: usize) -> f32 {
    let peak = 0.00015;
    if step < BRIDGE {
        return peak * ((step + 1) as f32 / BRIDGE as f32);
    }
    let x = (step + 1 - BRIDGE) as f32 / (TOTAL - BRIDGE) as f32;
    peak * (0.55 + 0.45 * (std::f32::consts::PI * x).cos())
}

/// Optional changes apply only to grouped 2K stream updates.
#[derive(Clone, Copy, Default, Debug, clap::Args)]
pub struct Tuning {
    /// Cap the padded rows per grouped batch (default 1536). Never split a fragment.
    #[arg(long, value_parser=clap::value_parser!(u32).range(256..=8192))]
    pub group_rows: Option<u32>,
    /// Cost of launching one grouped batch, in padded rows (default 145).
    /// Larger values favor fewer groups and can change routing thresholds.
    #[arg(long, value_parser=clap::value_parser!(u32).range(0..=8192))]
    pub group_overhead: Option<u32>,
    /// Fixed number of checkpointed blocks instead of the adaptive 2K policy.
    #[arg(long, value_parser=clap::value_parser!(u32).range(0..=24))]
    pub group_checkpoints: Option<u32>,
    /// Retain packed FFN, mixer and memory weights across fragments of one update (extra VRAM).
    #[arg(long)]
    pub reuse_weights: bool,
}

impl Tuning {
    fn for_update(self, docs: &[Vec<u32>], mode: Execution) -> Self {
        if mode == Execution::Grouped && docs.iter().all(|d| d.len() <= 2048) {
            self
        } else {
            Self::default()
        }
    }
    fn checkpoints(self, mode: Execution, rows: usize) -> usize {
        self.group_checkpoints
            .map_or_else(|| checkpoint_count(mode, rows), |n| n as usize)
    }
}

/// Return LM loss, pre-clip norm, valid targets, fragments, launches and padded rows.
pub fn update(
    model: &mut TransformerLm,
    mem: &mut NgramMemory,
    docs: &[Vec<u32>],
    mode: Execution,
    tuning: Tuning,
    step: usize,
) -> Result<(f64, f32, usize, usize, usize, usize)> {
    let targets = docs.iter().map(|x| x.len() - 1).sum::<usize>();
    ensure!(targets > 0 && model.optimizer_step() == step);
    let trace = std::env::var("SPARK_STEP_PROFILE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        == Some(step + 1);
    let mut lookup_time = 0.;
    let mut fragment_time = 0.;
    model.zero_grad();
    let mut total = 0.;
    let mut used = 0;
    let tuning = tuning.for_update(docs, mode);
    let batches = groups_with_overhead(
        docs,
        mode,
        tuning.group_rows.unwrap_or(1536) as usize,
        tuning
            .group_overhead
            .map_or(DEFAULT_GROUP_OVERHEAD, |v| v as usize),
    );
    if trace {
        for group in &batches {
            eprintln!(
                "fit_group step={} sequences={} width={}",
                step + 1,
                group.len(),
                group[0].len()
            );
        }
    }
    let mut processed_rows = 0;
    let mut fragments =
        rusting_brain::gpu_transformer::SparkFragments::new(model, tuning.reuse_weights);
    for sequences in &batches {
        let batch = TokenBatch::new(sequences)?;
        ensure!(batch.predicted() == sequences.iter().map(|s| s.len() - 1).sum::<usize>());
        processed_rows += batch.rows();
        let start = trace.then(std::time::Instant::now);
        let (rows, read) = gather_memory(mem, &batch);
        let launch = trace.then(std::time::Instant::now);
        let (loss, grad) = fragments.accumulate(
            &batch,
            &read,
            targets,
            tuning.checkpoints(mode, batch.rows()),
        )?;
        ensure!(loss.lm_loss.is_finite() && loss.auxiliary_loss.is_finite() && loss.mtp_loss == 0.);
        total += loss.lm_loss as f64 * batch.predicted() as f64;
        used += batch.predicted();
        let finished = trace.then(std::time::Instant::now);
        mem.accumulate(&rows, &grad)?;
        if let (Some(a), Some(b), Some(c)) = (start, launch, finished) {
            lookup_time += ((b - a) + c.elapsed()).as_secs_f64();
            fragment_time += (c - b).as_secs_f64();
        }
    }
    drop(fragments);
    ensure!(used == targets);
    // Each fragment used the full denominator before backward. Clip only once.
    let lr = rate(step);
    let opt = trace.then(std::time::Instant::now);
    let norm = training::step(model, lr, 1, 1.)?;
    ensure!(norm.is_finite() && model.optimizer_step() == step + 1);
    mem.step(5. * lr.max(0.000015))?;
    if let Some(opt) = opt {
        model.synchronize()?;
        eprintln!(
            "fit_profile step={} fragment_ms={:.3} lookup_ms={:.3} optimizer_ms={:.3}",
            step + 1,
            fragment_time * 1e3,
            lookup_time * 1e3,
            opt.elapsed().as_secs_f64() * 1e3
        );
    }
    Ok((
        total / targets as f64,
        norm,
        targets,
        docs.len(),
        batches.len(),
        processed_rows,
    ))
}

#[test]
fn tuning_keeps_long_windows_and_defaults() {
    use crate::spark500::{groups, groups_with_limit};
    let docs = vec![vec![1; 1024], vec![2; 1024], vec![3; 731], vec![4; 369]];
    let mode = Execution::Grouped;
    let base = Tuning::default();
    let tuned = Tuning {
        group_rows: Some(2048),
        group_overhead: Some(320),
        group_checkpoints: Some(0),
        reuse_weights: true,
    };
    assert_eq!(groups(&docs, mode), groups_with_limit(&docs, mode, 1536));
    let g = groups_with_limit(&docs, mode, 2048);
    assert_eq!(g[0].len(), 2);
    assert_eq!(
        g.concat(),
        docs.iter().map(Vec::as_slice).collect::<Vec<_>>()
    );
    assert_eq!(base.checkpoints(mode, 2048), 14);
    assert_eq!(tuned.for_update(&docs, mode).checkpoints(mode, 2048), 0);
    assert_eq!(
        tuned.for_update(&docs, Execution::Serial).group_overhead,
        None
    );
    assert_eq!(tuned.for_update(&docs, mode).group_overhead, Some(320));
    for n in [4096, 8192] {
        assert_eq!(tuned.for_update(&[vec![1; n]], mode).group_overhead, None);
        assert_eq!(
            tuned.for_update(&[vec![1; n]], mode).checkpoints(mode, n),
            24
        );
    }
}
