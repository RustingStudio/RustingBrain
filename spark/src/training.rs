//! Training operations common to pretraining and chat tuning.
use anyhow::{Context, Result};
use rusting_brain::{
    Matrix, NgramMemory, Optimizer, Precision, Schedule, TokenBatch, TransformerLm,
};
use std::fs::File;
use std::io::Write;
use std::path::Path;

#[derive(clap::Args)]
pub struct Device {
    /// Use CUDA (requires a build with `--features cuda`).
    #[arg(long)]
    pub gpu: bool,

    #[arg(long, default_value_t = 0)]
    pub gpu_device: usize,

    #[arg(long, default_value_t = 10_000)]
    pub gpu_memory_budget_mib: usize,

    /// Reduced precision on CUDA (TF32 GEMMs and a BF16 LM head).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub mixed_precision: bool,

    /// Hold the Adam moments in 8 bits on CUDA (10 bytes per weight).
    #[arg(long)]
    pub adam8: bool,

    /// Activation-checkpoint the first N distinct blocks on CUDA.
    #[arg(long, default_value_t = 0)]
    pub checkpoint_blocks: usize,
}

impl Device {
    pub fn prepare(&self, model: &mut TransformerLm, action: &str) -> Result<()> {
        if !self.gpu && (self.adam8 || self.checkpoint_blocks > 0) {
            println!("note: --adam8 and --checkpoint-blocks only take effect with --gpu");
        }
        if self.checkpoint_blocks > 0 {
            model.set_checkpoint(0..self.checkpoint_blocks.min(model.config.n_layers));
        }
        if self.gpu {
            #[cfg(feature = "cuda")]
            {
                if self.adam8 {
                    model.set_8bit_optimizer_state(true)?;
                }
                model.to_cuda(self.gpu_device, self.gpu_memory_budget_mib)?;
                println!(
                    "{action} on GPU {} (budget {} MiB){}",
                    self.gpu_device,
                    self.gpu_memory_budget_mib,
                    if self.mixed_precision {
                        ", mixed precision"
                    } else {
                        ", fp32"
                    }
                );
            }
            #[cfg(not(feature = "cuda"))]
            anyhow::bail!("--gpu needs the crate built with `--features cuda`");
        } else {
            println!("{action} on CPU (FP32)");
        }

        Ok(())
    }
}

#[derive(clap::Args)]
pub struct Intervals {
    /// Save a resumable checkpoint every N optimizer steps.
    #[arg(long, default_value_t = 500)]
    checkpoint_every: usize,

    /// Evaluate every N optimizer steps (0 = at every checkpoint).
    #[arg(long, default_value_t = 0)]
    eval_every: usize,

    /// Stop after this many optimizer steps (0 = finish the epochs).
    #[arg(long, default_value_t = 0)]
    max_steps: usize,

    /// Save and stop after this many seconds in this invocation (0 = unlimited).
    #[arg(long, default_value_t = 0)]
    run_seconds: u64,
}

impl Intervals {
    pub fn validate(&self) -> Result<()> {
        anyhow::ensure!(
            self.checkpoint_every > 0,
            "--checkpoint-every must be positive"
        );
        Ok(())
    }

    pub fn reached_limit(&self, step: usize) -> bool {
        self.max_steps > 0 && step >= self.max_steps
    }

    pub fn stop_reason(&self, step: usize, elapsed: std::time::Duration) -> Option<String> {
        if self.run_seconds > 0 && elapsed.as_secs() >= self.run_seconds {
            Some(format!("time budget reached at step {step}"))
        } else if self.reached_limit(step) {
            Some(format!(
                "reached --max-steps {} at step {step}",
                self.max_steps
            ))
        } else {
            None
        }
    }

    /// Final batches always save and evaluate. A skipped gradient update must
    /// not trigger a periodic action twice at the same optimizer step.
    pub fn due(&self, step: usize, advanced: bool, final_batch: bool) -> (bool, bool) {
        let save = final_batch || (advanced && step.is_multiple_of(self.checkpoint_every));
        let evaluate = if self.eval_every == 0 {
            save
        } else {
            final_batch || (advanced && step.is_multiple_of(self.eval_every))
        };
        (save, evaluate)
    }
}

pub fn optimizer(kind: &str, rate: f32, decay: f32, beta2: f32) -> Optimizer {
    if kind == "muon" {
        return Optimizer::muon(rate, decay);
    }
    let mut optimizer = Optimizer::adam_with_weight_decay(rate, decay);
    if let Optimizer::Adam { beta2: value, .. } = &mut optimizer {
        *value = beta2;
    }
    optimizer
}

pub fn schedule(peak: f32, warmup: usize, total: usize, floor: f32) -> Schedule {
    // A warmup-only run stays at peak if extended beyond the original plan.
    Schedule::warmup_cosine(peak, warmup, total).floor(if total <= warmup { 1.0 } else { floor })
}

pub fn step(model: &mut TransformerLm, rate: f32, parts: usize, clip: f32) -> Result<f32> {
    model.optimizer.set_learning_rate(rate);
    // RustingBrain clips the sum of microbatch gradients before scaling.
    let parts = parts as f32;
    let limit = if clip > 0.0 {
        clip * parts
    } else {
        f32::INFINITY
    };
    Ok(model.step_clipped(1.0 / parts, limit)? / parts)
}

pub fn gather_memory(memory: &NgramMemory, batch: &TokenBatch) -> (Vec<u32>, Matrix) {
    let mut rows = Vec::new();
    memory.rows_for_batch(batch, &mut rows);
    let mut gathered = Matrix::new(0, 0);
    memory.gather(&rows, &mut gathered);
    (rows, gathered)
}

pub fn create_parent(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    Ok(())
}

pub fn log_file(path: Option<&str>, header: &str) -> Result<Option<File>> {
    let Some(path) = path else { return Ok(None) };
    create_parent(Path::new(path))?;
    let mut file = File::options().create(true).append(true).open(path)?;
    if file.metadata()?.len() == 0 {
        writeln!(file, "{header}")?;
    }
    Ok(Some(file))
}

pub fn progress(checkpoint: &str, resume: bool, reset: bool, step: usize) -> (usize, usize) {
    if reset {
        println!("--reset-progress: data order starts fresh at step {step}");
    }
    if !resume || reset {
        return (0, 0);
    }
    let text = std::fs::read_to_string(format!("{checkpoint}.progress")).unwrap_or_default();
    let mut fields = text.split_whitespace();
    let mut next = || fields.next().and_then(|f| f.parse().ok()).unwrap_or(0);
    (next(), next())
}

pub fn save_checkpoint(
    model: &mut TransformerLm,
    memory: &NgramMemory,
    checkpoint: &str,
    ngram_file: &Path,
    epochs_done: usize,
    batches_done: usize,
) -> Result<()> {
    create_parent(Path::new(checkpoint))?;
    create_parent(ngram_file)?;
    #[cfg(feature = "cuda")]
    if model.on_device() {
        model.sync_from_device()?;
    }

    // Each rename protects one file. Save the progress marker last.
    let weights_tmp = format!("{checkpoint}.tmp");
    model.save_bin(&weights_tmp, Precision::F32)?;
    std::fs::rename(&weights_tmp, checkpoint)?;

    let opt_tmp = format!("{checkpoint}.opt.tmp");
    model.save_optimizer_state(&opt_tmp)?;
    std::fs::rename(&opt_tmp, format!("{checkpoint}.opt"))?;

    memory
        .save(ngram_file)
        .with_context(|| format!("saving n-gram memory {}", ngram_file.display()))?;

    let progress_tmp = format!("{checkpoint}.progress.tmp");
    std::fs::write(&progress_tmp, format!("{epochs_done} {batches_done}"))?;
    std::fs::rename(&progress_tmp, format!("{checkpoint}.progress"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checkpoint_and_validation_intervals() {
        let mut intervals = Intervals {
            checkpoint_every: 5,
            eval_every: 0,
            max_steps: 7,
            run_seconds: 10,
        };
        assert_eq!(intervals.due(5, true, false), (true, true));
        intervals.eval_every = 2;
        assert_eq!(intervals.due(5, true, false), (true, false));
        assert_eq!(intervals.due(6, true, false), (false, true));
        assert_eq!(intervals.due(10, false, false), (false, false));
        assert_eq!(intervals.due(7, false, true), (true, true));
        assert!(
            intervals
                .stop_reason(6, std::time::Duration::from_secs(10))
                .is_some()
        );
        assert!(
            intervals
                .stop_reason(7, std::time::Duration::ZERO)
                .is_some()
        );
    }

    #[test]
    fn warmup_and_cosine_floor() {
        let lr = schedule(1.0, 10, 100, 0.05);
        assert_eq!(lr.rate(0), 0.1);
        assert_eq!(lr.rate(9), 1.0);
        assert_eq!(lr.rate(10), 1.0);
        assert_eq!(lr.rate(200), 0.05);
    }

    #[test]
    fn extending_warmup_only_runs_keeps_the_peak() {
        for total in [4, 10] {
            let lr = schedule(1.0, 10, total, 0.05);
            assert_eq!(lr.rate(4), 0.5);
            assert_eq!(lr.rate(11), 1.0);
        }
    }
}
