//! One persistent owner per CUDA context. The coordinator bounds phase waits.
//! The optional CUDA pipeline also bounds direct worker-to-worker waits.

#[cfg(feature = "cuda")]
use rusting_brain::multi_gpu::pipeline::{self, Pipeline, Wire};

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
    spare: Option<GradientBuffer>,
    #[cfg(feature = "cuda")]
    exchange: Option<Pipeline>,
    #[cfg(feature = "nccl")]
    comm: Option<multi_gpu::nccl::Comm>,
}

impl Replica {
    fn place(&mut self, placement: Placement) -> Result<()> {
        self.model.set_checkpoint(0..placement.blocks);
        if let Some(_id) = placement.device {
            #[cfg(feature = "cuda")]
            {
                self.model.to_cuda(_id, placement.budget)?;
                for p in self.model.params_mut() {
                    p.release_device_shadows();
                }
            }
            #[cfg(not(feature = "cuda"))]
            anyhow::bail!("CUDA feature required");
        }
        multi_gpu::synchronize(&self.model)?;
        Ok(())
    }

    fn backward(
        &mut self,
        work: Vec<Micro>,
        totals: Vec<usize>,
        #[cfg(feature = "cuda")] mut peer: Option<pipeline::Endpoint>,
    ) -> Result<Local> {
        #[cfg(feature = "cuda")]
        let _profile =
            rusting_brain::gpu_transformer::fp8_profile::begin(self.model.optimizer_step() + 1);
        let start = Instant::now();
        self.model.zero_grad();
        let mut local = Local::default();
        let mut work = work.into_iter();
        while let Some(Micro {
            batch,
            rows,
            values,
        }) = work.next()
        {
            let n = batch.predicted();
            ensure!(n > 0, "empty microbatch");
            if local.unit != 0 {
                multi_gpu::rescale(&mut self.model, local.unit as f32 / n as f32)?;
            }
            #[cfg(feature = "cuda")]
            let exchange = if work.len() == 0 { peer.take() } else { None };
            #[cfg(feature = "cuda")]
            let (loss, mut grad, stats) =
                if let Some(peer) = exchange {
                    let (loss, grad, stats, ready) = self
                        .exchange
                        .as_mut()
                        .unwrap()
                        .finish_window(&mut self.model, peer, &batch, &values, &totals)?;
                    local.exchange = Some((ready, Instant::now()));
                    (loss, grad, stats)
                } else {
                    self.model
                        .accumulate_global_window(&batch, &values, &totals)?
                };
            #[cfg(not(feature = "cuda"))]
            let (loss, mut grad, stats) = self
                .model
                .accumulate_global_window(&batch, &values, &totals)?;
            ensure!(
                loss.auxiliary_loss.is_finite() && loss.mtp_loss.is_finite(),
                "nonfinite auxiliary loss"
            );
            local.mtp += loss.mtp_loss as f64 * n as f64;
            local.aux += loss.auxiliary_loss as f64 * n as f64;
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
        local.compute = if let Some((ready, _)) = local.exchange {
            ready.duration_since(start)
        } else {
            multi_gpu::synchronize(&self.model)?;
            start.elapsed()
        };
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
    compute: Duration,
    exchange: Option<(Instant, Instant)>,
    mtp: f64,
    aux: f64,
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
                    spare: None,
                    #[cfg(feature = "cuda")]
                    exchange: None,
                    #[cfg(feature = "nccl")]
                    comm: None,
                };
                for job in rx {
                    job(&mut replica);
                }
                #[cfg(feature = "cuda")]
                rusting_brain::gpu_transformer::finish_fp8();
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
    #[cfg(feature = "cuda")]
    pipeline: bool,
    stale: bool,
    failed: bool,
    step: usize,
    depth: usize,
    lookup_floor: f32,
    pub audit: bool,
    duplex: bool,
    pub samples: Vec<f32>,
    #[cfg(test)]
    inject: Option<usize>,
    #[cfg(test)]
    overflow: bool,
    #[cfg(test)]
    gradients: Vec<f32>,
}

#[derive(Debug)]
pub struct Report {
    pub compute: [Duration; 2],
    pub optimizer: Duration,
    pub mtp: f64,
    pub aux: f64,
    pub targets: Vec<usize>,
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
        model: TransformerLm,
        placements: &[Placement],
        nccl: bool,
        timeout: Duration,
    ) -> Result<Self> {
        Self::with_transport(
            model,
            placements,
            if nccl { "nccl" } else { "host" },
            timeout,
        )
    }

    pub fn with_transport(
        mut model: TransformerLm,
        placements: &[Placement],
        transport: &str,
        timeout: Duration,
    ) -> Result<Self> {
        let nccl = transport == "nccl";
        let pipeline = matches!(transport, "pipeline" | "bf16");
        ensure!(
            nccl || pipeline || transport == "host",
            "unknown gradient transport"
        );
        ensure!(
            !pipeline
                || (cfg!(feature = "cuda")
                    && placements.len() == 2
                    && placements[0].device.is_some()),
            "pipelined exchange requires two CUDA devices"
        );
        #[cfg(feature = "cuda")]
        let wire = if transport == "bf16" {
            Wire::Bf16
        } else {
            Wire::F32
        };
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
        let depth = model.config.mtp.as_ref().map_or(0, |h| h.depth);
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
            #[cfg(feature = "cuda")]
            pipeline,
            stale: false,
            failed: false,
            step,
            depth,
            lookup_floor: 0.,
            audit: false,
            duplex: cfg!(feature = "cuda")
                && !nccl
                && !pipeline
                && placements[0].device.is_some()
                && std::env::var_os("SPARK_DUPLEX").is_some(),
            samples: vec![],
            #[cfg(test)]
            inject: None,
            #[cfg(test)]
            overflow: false,
            #[cfg(test)]
            gradients: vec![],
        };
        if placements.len() == 2 {
            team.verify()?;
            let duplex = team.duplex;
            team.both(move |rank, r| {
                if duplex && rank == 0 {
                    r.spare = Some(GradientBuffer::new(&mut r.model, false)?);
                }
                r.buffer = Some(GradientBuffer::new(&mut r.model, nccl || pipeline)?);
                #[cfg(feature = "cuda")]
                if pipeline {
                    let bytes = if std::env::var_os("SPARK_SMALL_BUCKETS").is_some() {
                        // Exercise early downloads even on the compact fixture.
                        8 << 10
                    } else {
                        32 << 20
                    };
                    r.exchange = Some(Pipeline::new(&mut r.model, wire, bytes)?);
                }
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
            r.place(placement)?;
            #[cfg(feature = "cuda")]
            if let Some(exchange) = &mut r.exchange {
                exchange.rebind(&mut r.model)?;
            }
            Ok(())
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
        self.primary(move |m| Ok(m.validation_lm(&batch, &values)?))
    }

    pub fn set_lookup_floor(&mut self, floor: f32) {
        self.lookup_floor = floor;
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
        self.update_masked(memory, windows, None, first, rate, clip)
    }

    pub fn update_masked(
        &mut self,
        memory: &mut NgramMemory,
        windows: &[Vec<u32>],
        masks: Option<&[Vec<bool>]>,
        first: usize,
        rate: f32,
        clip: f32,
    ) -> Result<Report> {
        ensure!(!self.failed, "restart from the last complete generation");
        let result = self.try_update(memory, windows, masks, first, rate, clip);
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
        masks: Option<&[Vec<bool>]>,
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
            windows.iter().all(|w| w.len() >= 2)
                && masks.is_none_or(|m| m.len() == windows.len()
                    && m.iter().zip(windows).all(|(m, w)| m.len() == w.len()))
                && rate.is_finite()
                && rate > 0.
                && clip > 0.,
            "invalid update"
        );
        if dual && self.stale {
            self.resync()?;
        }

        let mut totals = vec![0usize; self.depth + 1];
        for (i, w) in windows.iter().enumerate() {
            for (d, count) in totals.iter_mut().enumerate() {
                *count += masks.map_or_else(
                    || w.len().saturating_sub(d + 1),
                    |m| m[i].iter().skip(d + 1).filter(|&&b| b).count(),
                );
            }
        }
        #[cfg(feature = "cuda")]
        let mut peers = if dual && self.pipeline {
            pipeline::pair(self.workers[0].timeout).map(Some)
        } else {
            [None, None]
        };
        let mut pending = Vec::new();
        let mut offset = 0;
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
                let mut batch = TokenBatch::new(chunk)?;
                if let Some(m) = masks {
                    let mut flags = vec![false; batch.rows()];
                    for (dst, src) in flags
                        .chunks_mut(batch.seq_len())
                        .zip(&m[offset..offset + chunk.len()])
                    {
                        dst[..src.len()].copy_from_slice(src);
                    }
                    batch = batch.with_loss_mask(&flags)?;
                }
                offset += chunk.len();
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
            let counts = totals.clone();
            #[cfg(feature = "cuda")]
            let exchange = peers[rank].take();

            pending.push(worker.submit(move |r| {
                #[cfg(test)]
                ensure!(!fail, "deliberate worker failure");
                r.backward(
                    work,
                    counts,
                    #[cfg(feature = "cuda")]
                    exchange,
                )
            })?);
        }
        let mut exchanges = Vec::new();
        let mut stats = Vec::new();
        let mut loss = 0.;
        let (mut mtp, mut aux, mut compute) = (0., 0., [Duration::ZERO; 2]);
        let mut units = [0; 2];
        let mut counts = [0; 2];
        for (rank, rx) in pending.into_iter().enumerate() {
            let local = self.workers[rank].wait(rx)?;
            exchanges.extend(local.exchange);
            let then = Instant::now();
            for (rows, grad) in local.sparse {
                memory.accumulate(&rows, &grad)?;
            }
            lookup += then.elapsed();
            loss += local.loss;
            mtp += local.mtp;
            aux += local.aux;
            compute[rank] = local.compute;
            counts[rank] = local.predicted;
            units[rank] = local.unit;
            stats.extend(local.stats);
        }
        let predicted = counts.iter().sum::<usize>();
        ensure!(
            predicted == totals[0] && counts[0] > 0 && (!dual || counts[1] > 0),
            "worker prediction count mismatch"
        );
        ensure!(
            loss.is_finite()
                && mtp.is_finite()
                && (self.depth == 0 || totals[1] == 0 || mtp > 0.)
                && memory.gradients_finite()
                && stats.iter().all(|q| q.is_finite()),
            "nonfinite loss, sparse gradient or router"
        );
        #[cfg(test)]
        if self.overflow {
            self.workers.last().unwrap().call(|r| {
                r.model.final_norm.weight.grad.data[0] = f32::NAN;
                Ok(())
            })?;
        }
        // Count only exchange time exposed after the last backward.
        // Earlier copies can run during the other GPU's compute.
        let begin_sync = exchanges
            .iter()
            .map(|e| e.0)
            .max()
            .unwrap_or_else(Instant::now);
        let factors = units.map(|n| n as f32 / predicted as f32);
        let mut transfer = exchanges
            .iter()
            .map(|e| e.1)
            .max()
            .map_or(Duration::ZERO, |end| end.duration_since(begin_sync));
        let (norm, scale) = if dual {
            let nccl = self.nccl;
            let mut start = 0;
            let mut previous: Option<Arc<GradientBuffer>> = None;
            loop {
                #[cfg(feature = "cuda")]
                let pending = previous.clone();
                let pull = Instant::now();
                let [mut left, right] = self.both(move |rank, r| {
                    if nccl && start == 0 {
                        multi_gpu::rescale(&mut r.model, factors[rank])?;
                        #[cfg(feature = "nccl")]
                        multi_gpu::nccl::sum(&mut r.model, r.comm.as_ref().unwrap())?;
                    }
                    let mut buffer = r.buffer.take().unwrap();
                    #[cfg(feature = "cuda")]
                    if let Some(prev) = &pending {
                        buffer.exchange(&mut r.model, start, prev)?;
                        return Ok(buffer);
                    }
                    buffer.pull(&mut r.model, start)?;
                    Ok(buffer)
                })?;
                transfer += pull.elapsed();
                let next = left.next();
                left.reduce(&right, if nccl { [1., 1.] } else { factors })?;
                let reduced = Arc::new(left);
                let recycled = previous
                    .take()
                    .map(Arc::try_unwrap)
                    .transpose()
                    .map_err(|_| anyhow!("previous bucket still borrowed"))?;
                let ready = if self.duplex && next.is_some() {
                    previous = Some(reduced);
                    None
                } else {
                    let copy = reduced.clone();
                    let then = Instant::now();
                    self.both(move |_, r| copy.push(&mut r.model).map_err(Into::into))?;
                    transfer += then.elapsed();
                    Some(
                        Arc::try_unwrap(reduced)
                            .map_err(|_| anyhow!("gradient buffer still borrowed"))?,
                    )
                };
                self.workers[0].call(move |r| {
                    if recycled.is_some() {
                        r.spare = recycled;
                    }
                    r.buffer = ready.or_else(|| r.spare.take());
                    Ok(())
                })?;
                self.workers[1].call(move |r| {
                    r.buffer = Some(right);
                    Ok(())
                })?;
                if let Some(n) = next {
                    start = n;
                } else {
                    break;
                }
            }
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
        if self.audit {
            self.samples = self.primary(move |m| Ok(multi_gpu::samples(m, true, scale)?))?;
        }
        let sync = begin_sync.elapsed();
        let scale = if norm > clip {
            scale * (clip / norm)
        } else {
            scale
        };
        let optimizing = Instant::now();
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
        let dense = optimizing.elapsed();
        memory.step((5. * rate).max(self.lookup_floor))?;
        let optimizer = dense + then.elapsed();
        lookup += then.elapsed();
        if self.audit {
            let w = if dual {
                let [a, b] = self.both(|_, r| Ok(multi_gpu::samples(&mut r.model, false, 1.)?))?;
                let e = a
                    .iter()
                    .zip(&b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0f32, f32::max);
                ensure!(e <= 1e-7, "replica weight disagreement {e}");
                use sha2::{Digest, Sha256};
                let hash = |v: &Vec<f32>| {
                    let mut h = Sha256::new();
                    for x in v {
                        h.update(x.to_le_bytes());
                    }
                    format!("{:x}", h.finalize())
                };
                println!(
                    "audit_step={expected} replica0={} replica1={} max_error={e}",
                    hash(&a),
                    hash(&b)
                );
                a
            } else {
                self.primary(|m| Ok(multi_gpu::samples(m, false, 1.)?))?
            };
            self.samples.extend(w);
            ensure!(
                self.samples.iter().all(|v| v.is_finite()),
                "nonfinite audit"
            );
        }
        self.step = expected;
        Ok(Report {
            mtp: mtp / predicted as f64,
            aux: aux / predicted as f64,
            targets: totals,
            compute,
            optimizer,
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
