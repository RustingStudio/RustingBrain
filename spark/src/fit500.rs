//! The real trainer and the synthetic probe share one global optimizer update.
use crate::{
    spark500::{Execution, checkpoint_count, groups},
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
/// Return LM loss, pre-clip norm, valid targets, fragments, launches and padded rows.
pub fn update(
    model: &mut TransformerLm,
    mem: &mut NgramMemory,
    docs: &[Vec<u32>],
    mode: Execution,
    step: usize,
) -> Result<(f64, f32, usize, usize, usize, usize)> {
    let targets = docs.iter().map(|x| x.len() - 1).sum::<usize>();
    ensure!(targets > 0 && model.optimizer_step() == step);
    model.zero_grad();
    let mut total = 0.;
    let mut used = 0;
    let batches = groups(docs, mode);
    let mut processed_rows = 0;
    for sequences in &batches {
        let batch = TokenBatch::new(sequences)?;
        ensure!(batch.predicted() == sequences.iter().map(|s| s.len() - 1).sum::<usize>());
        processed_rows += batch.rows();
        model.set_checkpoint(0..checkpoint_count(mode, batch.rows()));
        let (rows, read) = gather_memory(mem, &batch);
        let (loss, grad) = model.accumulate_spark_fragment(&batch, &read, targets)?;
        ensure!(loss.lm_loss.is_finite() && loss.auxiliary_loss.is_finite() && loss.mtp_loss == 0.);
        total += loss.lm_loss as f64 * batch.predicted() as f64;
        used += batch.predicted();
        mem.accumulate(&rows, &grad)?;
    }
    ensure!(used == targets);
    // Each fragment used the full denominator before backward. Clip only once.
    let lr = rate(step);
    let norm = training::step(model, lr, 1, 1.)?;
    ensure!(norm.is_finite() && model.optimizer_step() == step + 1);
    mem.step(5. * lr.max(0.000015))?;
    Ok((
        total / targets as f64,
        norm,
        targets,
        docs.len(),
        batches.len(),
        processed_rows,
    ))
}
