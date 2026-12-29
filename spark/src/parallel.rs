//! One persistent owner for each CUDA context. No worker waits for another
//! worker in the host transport. All phases have a bounded coordinator wait.

use crate::training::gather_memory;
use anyhow::{Context, Result, anyhow, ensure};
use rusting_brain::{
    Matrix, NgramMemory, TokenBatch, TransformerLm,
    multi_gpu::{self, GradientBuffer},
};
use std::{
    sync::{Arc, mpsc},
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug)]
pub struct Placement {
    pub device: Option<usize>,
    pub micro: usize,
    pub blocks: usize,
    pub budget: usize,
}

struct Replica {
    model: TransformerLm,
    buffer: Option<GradientBuffer>,
    #[cfg(feature = "nccl")]
    comm: Option<multi_gpu::nccl::Comm>,
}

impl Replica {
    fn place(&mut self, placement: Placement) -> Result<()> {
        self.model.set_checkpoint(0..placement.blocks);
        if let Some(_id) = placement.device {
            #[cfg(feature = "cuda")]
            self.model.to_cuda(_id, placement.budget)?;
            #[cfg(not(feature = "cuda"))]
            anyhow::bail!("CUDA feature required");
        }
        multi_gpu::synchronize(&self.model)?;
        Ok(())
    }

    fn backward(&mut self, work: Vec<Micro>) -> Result<Local> {
        self.model.zero_grad();
        let mut local = Local::default();
        for Micro {
            batch,
            rows,
            values,
        } in work
        {
            let n = batch.predicted();
            ensure!(n > 0, "empty microbatch");
            if local.unit != 0 {
                multi_gpu::rescale(&mut self.model, local.unit as f32 / n as f32)?;
            }
            let (loss, mut grad, stats) =
                self.model.accumulate_window_gradients(&batch, &values)?;
            local.loss += loss.lm_loss as f64 * n as f64;
            local.predicted += n;
            local.unit = n;
            local.stats.extend(stats);
            // Equal-length complete windows. The local loss is already a mean.
            let windows = batch.lengths().len();
            if windows > 1 {
                for g in &mut grad.data {
                    *g *= windows as f32;
                }
            }
            local.sparse.push((rows, grad));
        }
        multi_gpu::synchronize(&self.model)?;
        Ok(local)
    }
}

struct Micro {
    batch: TokenBatch,
    rows: Vec<u32>,
    values: Matrix,
}

#[derive(Default)]
struct Local {
    loss: f64,
    predicted: usize,
    unit: usize,
    sparse: Vec<(Vec<u32>, Matrix)>,
    stats: Vec<f32>,
}

type Job = Box<dyn FnOnce(&mut Replica) + Send>;

struct Worker {
    tx: Option<mpsc::Sender<Job>>,
    stopped: mpsc::Receiver<()>,
    timeout: Duration,
    placement: Placement,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.tx.take();
        // Let normal CUDA destructors finish on their owner thread. A stopped
        // driver or collective must never prevent a failed job from exiting.
        let _ = self
            .stopped
            .recv_timeout(self.timeout.min(Duration::from_secs(3)));
    }
}

impl Worker {
    fn new(model: TransformerLm, placement: Placement, timeout: Duration) -> Result<Self> {
        let (tx, rx) = mpsc::channel::<Job>();
        let (done, stopped) = mpsc::channel();
        std::thread::Builder::new()
            .name(format!("replica-{:?}", placement.device))
            .stack_size(16 << 20)
            .spawn(move || {
                let mut replica = Replica {
                    model,
                    buffer: None,
                    #[cfg(feature = "nccl")]
                    comm: None,
                };
                for job in rx {
                    job(&mut replica);
                }
                drop(replica);
                let _ = done.send(());
            })?;
        let worker = Self {
            tx: Some(tx),
            stopped,
            timeout,
            placement,
        };
        worker.call(move |r| r.place(placement))?;
        Ok(worker)
    }

    fn submit<T: Send + 'static>(
        &self,
        f: impl FnOnce(&mut Replica) -> Result<T> + Send + 'static,
    ) -> Result<mpsc::Receiver<Result<T>>> {
        let (tx, rx) = mpsc::channel();
        self.tx
            .as_ref()
            .unwrap()
            .send(Box::new(move |r| {
                let _ = tx.send(f(r));
            }))
            .map_err(|_| anyhow!("training worker exited"))?;
        Ok(rx)
    }

    fn wait<T>(&self, rx: mpsc::Receiver<Result<T>>) -> Result<T> {
        rx.recv_timeout(self.timeout)
            .with_context(|| format!("worker {:?} failed or timed out", self.placement.device))?
    }

    fn call<T: Send + 'static>(
        &self,
        f: impl FnOnce(&mut Replica) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        self.wait(self.submit(f)?)
    }
}

pub struct Team {
    workers: Vec<Worker>,
    nccl: bool,
    stale: bool,
    failed: bool,
    step: usize,
    #[cfg(test)]
    inject: Option<usize>,
    #[cfg(test)]
    overflow: bool,
    #[cfg(test)]
    gradients: Vec<f32>,
}

#[derive(Debug)]
pub struct Report {
    pub loss: f64,
    /// Actual prediction counts returned by the two backward passes.
    pub predicted: [usize; 2],
    pub norm: f32,
    pub lookup: Duration,
    pub transfer: Duration,
    pub sync: Duration,
    pub threshold: f32,
    pub updates: usize,
}

impl Team {
    pub fn new(
        mut model: TransformerLm,
        placements: &[Placement],
        nccl: bool,
        timeout: Duration,
    ) -> Result<Self> {
        ensure!(
            !model.on_device() && (1..=2).contains(&placements.len()),
            "expected one or two replicas of a host model"
        );
        ensure!(
            !timeout.is_zero()
                && placements
                    .iter()
                    .all(|p| p.micro > 0 && p.blocks <= model.config.n_layers),
            "invalid placement"
        );
        if placements.len() == 2 {
            let (a, b) = (placements[0].device, placements[1].device);
            ensure!(
                (a.is_none() && b.is_none()) || (a.is_some() && b.is_some() && a != b),
                "need distinct GPUs"
            );
        }
        ensure!(
            !nccl
                || (cfg!(feature = "nccl")
                    && placements.len() == 2
                    && placements[0].device.is_some()),
            "NCCL requires two GPUs and --features nccl"
        );
        let step = model.optimizer_step();
        let count = multi_gpu::inventory(&mut model)
            .iter()
            .map(|t| t.rows * t.cols)
            .sum::<usize>();
        ensure!(
            count == model.parameter_counts().total,
            "incomplete dense inventory ({count})"
        );
        let mut workers = Vec::new();
        if placements.len() == 2 {
            workers.push(Worker::new(model.clone(), placements[0], timeout)?);
        }
        workers.push(Worker::new(model, *placements.last().unwrap(), timeout)?);
        let team = Self {
            workers,
            nccl,
            stale: false,
            failed: false,
            step,
            #[cfg(test)]
            inject: None,
            #[cfg(test)]
            overflow: false,
            #[cfg(test)]
            gradients: vec![],
        };
        if placements.len() == 2 {
            team.verify()?;
            team.both(move |_, r| {
                r.buffer = Some(GradientBuffer::new(&mut r.model, nccl)?);
                Ok(())
            })?;
            #[cfg(feature = "nccl")]
            if nccl {
                let id = multi_gpu::nccl::id()?;
                team.both(move |rank, r| {
                    r.comm = Some(multi_gpu::nccl::connect(&r.model, rank, id)?);
                    Ok(())
                })?;
            }
        }
        Ok(team)
    }

    fn both<T: Send + 'static>(
        &self,
        f: impl Fn(usize, &mut Replica) -> Result<T> + Send + Clone + 'static,
    ) -> Result<[T; 2]> {
        let first = f.clone();
        let a = self.workers[0].submit(move |r| first(0, r))?;
        let b = self.workers[1].submit(move |r| f(1, r))?;
        Ok([self.workers[0].wait(a)?, self.workers[1].wait(b)?])
    }

    fn verify(&self) -> Result<()> {
        let [a, b] = self.both(|_, r| {
            Ok((
                multi_gpu::inventory(&mut r.model),
                r.model.optimizer_step(),
                r.model.depth_thresholds().to_vec(),
                r.model.depth_updates(),
            ))
        })?;
        ensure!(
            a == b && a.1 == self.step,
            "replica inventory or training state mismatch"
        );
        Ok(())
    }

    /// The primary owns the only 8K window. Refresh the idle replica once,
    /// including FP32 moments and routing state, before using it again.
    fn resync(&mut self) -> Result<()> {
        let snapshot = self.primary(|m| Ok(multi_gpu::host_snapshot(m)?))?;
        let placement = self.workers[1].placement;
        self.workers[1].call(move |r| {
            r.model = snapshot;
            r.place(placement)
        })?;
        self.verify()?;
        self.stale = false;
        Ok(())
    }

    pub(crate) fn primary<T: Send + 'static>(
        &self,
        f: impl FnOnce(&mut TransformerLm) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        ensure!(!self.failed, "failed workers cannot publish state");
        self.workers[0].call(move |r| f(&mut r.model))
    }

    pub fn evaluate(&self, batch: TokenBatch, values: Matrix) -> Result<f32> {
        self.primary(move |m| Ok(m.evaluate_memory(&batch, &values)?.lm_loss))
    }

    pub fn step(&self) -> usize {
        self.step
    }

    pub fn configure(&mut self, placements: &[Placement]) -> Result<()> {
        ensure!(
            placements.len() == self.workers.len(),
            "missing worker configuration"
        );
        for (worker, &p) in self.workers.iter_mut().zip(placements) {
            ensure!(
                p.device == worker.placement.device && p.micro > 0,
                "invalid worker configuration"
            );
            worker.call(move |r| {
                ensure!(
                    p.blocks <= r.model.config.n_layers,
                    "invalid checkpoint count"
                );
                r.model.set_checkpoint(0..p.blocks);
                Ok(())
            })?;
            worker.placement = p;
        }
        Ok(())
    }

    /// Failure poisons the group. In particular a launch failure during
    /// commit can never publish a partially updated generation.
    pub fn update(
        &mut self,
        memory: &mut NgramMemory,
        windows: &[Vec<u32>],
        first: usize,
        rate: f32,
        clip: f32,
    ) -> Result<Report> {
        ensure!(!self.failed, "restart from the last complete generation");
        let result = self.try_update(memory, windows, first, rate, clip);
        if result.is_err() {
            memory.discard_gradients();
            self.failed = true;
        }
        result
    }

    fn try_update(
        &mut self,
        memory: &mut NgramMemory,
        windows: &[Vec<u32>],
        first: usize,
        rate: f32,
        clip: f32,
    ) -> Result<Report> {
        let dual = self.workers.len() == 2 && windows.len() > 1;
        ensure!(
            first > 0
                && (if dual {
                    first < windows.len()
                } else {
                    first == windows.len()
                }),
            "invalid window split"
        );
        ensure!(
            windows.iter().all(|w| w.len() == windows[0].len())
                && rate.is_finite()
                && rate > 0.
                && clip > 0.,
            "invalid update"
        );
        if dual && self.stale {
            self.resync()?;
        }

        let mut pending = Vec::new();
        let mut lookup = Duration::ZERO;
        for (rank, part) in [&windows[..first], &windows[first..]]
            .into_iter()
            .enumerate()
        {
            if part.is_empty() {
                continue;
            }
            let then = Instant::now();
            let worker = &self.workers[rank];
            let mut work = Vec::new();
            for chunk in part.chunks(worker.placement.micro) {
                let batch = TokenBatch::new(chunk)?;
                let (rows, values) = gather_memory(memory, &batch);
                work.push(Micro {
                    batch,
                    rows,
                    values,
                });
            }
            lookup += then.elapsed();
            #[cfg(test)]
            let fail = self.inject == Some(rank);
            pending.push(worker.submit(move |r| {
                #[cfg(test)]
                ensure!(!fail, "deliberate worker failure");
                r.backward(work)
            })?);
        }
        let mut stats = Vec::new();
        let mut loss = 0.;
        let mut units = [0; 2];
        let mut counts = [0; 2];
        for (rank, rx) in pending.into_iter().enumerate() {
            let local = self.workers[rank].wait(rx)?;
            let then = Instant::now();
            for (rows, grad) in local.sparse {
                memory.accumulate(&rows, &grad)?;
            }
            lookup += then.elapsed();
            loss += local.loss;
            counts[rank] = local.predicted;
            units[rank] = local.unit;
            stats.extend(local.stats);
        }
        let predicted = counts.iter().sum::<usize>();
        ensure!(
            predicted == windows.len() * (windows[0].len() - 1)
                && counts[0] > 0
                && (!dual || counts[1] > 0),
            "worker prediction count mismatch"
        );
        ensure!(
            loss.is_finite() && memory.gradients_finite() && stats.iter().all(|q| q.is_finite()),
            "nonfinite loss, sparse gradient or router"
        );
        #[cfg(test)]
        if self.overflow {
            self.workers.last().unwrap().call(|r| {
                r.model.final_norm.weight.grad.data[0] = f32::NAN;
                Ok(())
            })?;
        }
        let begin_sync = Instant::now();
        let factors = units.map(|n| n as f32 / predicted as f32);
        let mut transfer = Duration::ZERO;
        let (norm, scale) = if dual {
            let nccl = self.nccl;
            let [mut left, right] = self.both(move |rank, r| {
                if nccl {
                    multi_gpu::rescale(&mut r.model, factors[rank])?;
                    #[cfg(feature = "nccl")]
                    multi_gpu::nccl::sum(&mut r.model, r.comm.as_ref().unwrap())?;
                }
                let mut buffer = r.buffer.take().unwrap();
                buffer.pull(&mut r.model)?;
                Ok(buffer)
            })?;
            transfer += begin_sync.elapsed();
            left.reduce(&right, if nccl { [1., 1.] } else { factors })?;
            let reduced = Arc::new(left);
            let copy = reduced.clone();
            let then = Instant::now();
            self.both(move |_, r| copy.push(&mut r.model).map_err(Into::into))?;
            transfer += then.elapsed();
            let left =
                Arc::try_unwrap(reduced).map_err(|_| anyhow!("gradient buffer still borrowed"))?;
            self.workers[0].call(move |r| {
                r.buffer = Some(left);
                Ok(())
            })?;
            self.workers[1].call(move |r| {
                r.buffer = Some(right);
                Ok(())
            })?;
            let [a, b] = self.both(|_, r| Ok(r.model.grad_norm()?))?;
            ensure!(
                b.is_finite() && (a - b).abs() <= 1e-4 * a.max(1.),
                "reduced gradient mismatch or overflow"
            );
            (a, 1.)
        } else {
            (
                self.primary(|m| Ok(m.grad_norm()?))? * factors[0],
                factors[0],
            )
        };
        ensure!(norm.is_finite(), "nonfinite gradient norm");
        #[cfg(test)]
        {
            self.gradients = self.primary(move |m| {
                #[cfg(feature = "cuda")]
                m.sync_from_device()?;
                Ok(m.params_mut()
                    .into_iter()
                    .flat_map(|p| p.grad.data.iter().map(|g| g * scale))
                    .collect())
            })?;
        }
        let sync = begin_sync.elapsed();
        let scale = if norm > clip {
            scale * (clip / norm)
        } else {
            scale
        };
        let expected = self.step + 1;
        let commit = move |_: usize, r: &mut Replica| {
            let m = &mut r.model;
            m.optimizer.set_learning_rate(rate);
            m.step(scale);
            multi_gpu::synchronize(m)?;
            m.commit_window_quantiles(&stats)?;
            ensure!(m.optimizer_step() == expected, "incorrect optimizer step");
            Ok((
                m.depth_thresholds().first().copied().unwrap_or_default(),
                m.depth_updates(),
            ))
        };
        let (threshold, updates) = if dual {
            let [a, b] = self.both(commit)?;
            ensure!(a == b, "routing diverged");
            a
        } else {
            self.stale = self.workers.len() == 2;
            self.workers[0].call(move |r| commit(0, r))?
        };
        let then = Instant::now();
        memory.step(5. * rate)?;
        lookup += then.elapsed();
        self.step = expected;
        Ok(Report {
            loss: loss / predicted as f64,
            predicted: counts,
            norm,
            lookup,
            transfer,
            sync,
            threshold,
            updates,
        })
    }
}

#[cfg(test)]
mod tests;
