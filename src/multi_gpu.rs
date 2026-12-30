//! Synchronous data-parallel primitives for replicated transformer training.
//! A worker owns one model. Exchange gradients after backward, validate the
//! reduced norm everywhere, then give every worker the same step scale.

use crate::{NetworkError, TransformerLm};
use rayon::prelude::*;

#[cfg(feature = "cuda")]
use crate::cuda_training::cuda_err;

#[cfg(feature = "cuda")]
pub mod pipeline;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    /// Index in the optimizer/checkpoint order (tied weights occur once).
    pub index: usize,
    pub rows: usize,
    pub cols: usize,
    pub device: bool,
}

pub fn inventory(model: &mut TransformerLm) -> Vec<Tensor> {
    model
        .params_mut()
        .into_iter()
        .enumerate()
        .filter(|(_, p)| !p.is_frozen())
        .map(|(index, p)| Tensor {
            index,
            rows: p.value.rows,
            cols: p.value.cols,
            device: p.is_on_device(),
        })
        .collect()
}

/// Estimate the whole-window split that minimizes the slower worker's time.
/// Use compute times only (no transfer waits), and keep the current assignment
/// unless the predicted improvement exceeds 5%. Feed it warmup measurements,
/// then freeze the split so later updates and restarts are reproducible.
pub fn balanced_split(windows: usize, first: usize, compute: [std::time::Duration; 2]) -> usize {
    if first == 0 || first >= windows || compute.iter().any(|d| d.is_zero()) {
        return first;
    }
    let a = compute[0].as_secs_f64() / first as f64;
    let b = compute[1].as_secs_f64() / (windows - first) as f64;
    let cost = |n: usize| (a * n as f64).max(b * (windows - n) as f64);
    // The maximum of two affine times attains its discrete minimum
    // on one side of their intersection.
    let lo = ((windows as f64 * b / (a + b)) as usize).clamp(1, windows - 1);
    let hi = (lo + 1).min(windows - 1);
    let best = if cost(lo) <= cost(hi) { lo } else { hi };
    if cost(best) < 0.95 * cost(first) {
        best
    } else {
        first
    }
}

/// Change the unit of an accumulated sum of local means. Before adding a
/// microbatch with N predictions, multiply the old sum by previous_N / N.
/// The resulting buffer represents sum(token gradients) / N.
pub fn rescale(model: &mut TransformerLm, factor: f32) -> Result<(), NetworkError> {
    if !factor.is_finite() || factor <= 0.0 {
        return Err(NetworkError::InvalidConfig("invalid gradient unit".into()));
    }
    if factor == 1.0 {
        return Ok(());
    }
    for p in model.params_mut().into_iter().filter(|p| !p.is_frozen()) {
        #[cfg(feature = "cuda")]
        if let Some(d) = &mut p.device {
            d.clear_grad()?;
            let context = d.context().clone();
            let n = p.value.data.len();
            crate::gpu_transformer::scale_device(&context, d.negated_grad_mut(), n, factor)?;
            continue;
        }
        p.grad.data.iter_mut().for_each(|g| *g *= factor);
    }
    Ok(())
}

enum Storage {
    Host(Vec<f32>),
    #[cfg(feature = "cuda")]
    Pinned(cudarc::driver::PinnedHostSlice<f32>),
}

/// Reusable FP32 staging space. Device slots retain RustingBrain's negative
/// gradient convention in both directions. Host slots use positive gradients.
/// NCCL handles device tensors separately and needs only the host slots.
pub struct GradientBuffer {
    layout: Vec<Tensor>,
    host_only: bool,
    storage: Storage,
    range: std::ops::Range<usize>,
    total: usize,
}

impl GradientBuffer {
    pub fn new(model: &mut TransformerLm, host_only: bool) -> Result<Self, NetworkError> {
        let layout = inventory(model);
        let total: usize = layout
            .iter()
            .filter(|t| !host_only || !t.device)
            .map(|t| t.rows * t.cols)
            .sum();
        let len = total.min(if std::env::var_os("SPARK_SMALL_BUCKETS").is_some() {
            128 * 1024
        } else {
            16 * 1024 * 1024
        }); // 64 MiB cap per bucket
        #[cfg(feature = "cuda")]
        if let Some(context) = &model.device
            && !host_only
        {
            // Portable across the two contexts. Write-combined pages are
            // unsuitable because reduction reads every element on the CPU.
            // SAFETY: all slots are initialized before the buffer is read.
            let mut pinned = unsafe {
                context.stream.context().alloc_pinned_with_flags::<f32>(
                    len,
                    cudarc::driver::sys::CU_MEMHOSTALLOC_PORTABLE,
                )
            }
            .map_err(cuda_err("allocate pinned gradients"))?;
            pinned
                .as_mut_slice()
                .map_err(cuda_err("initialize pinned gradients"))?
                .fill(0.);
            return Ok(Self {
                layout,
                host_only,
                storage: Storage::Pinned(pinned),
                range: 0..len,
                total,
            });
        }
        Ok(Self {
            layout,
            host_only,
            storage: Storage::Host(vec![0.; len]),
            range: 0..len,
            total,
        })
    }

    fn values(&self) -> Result<&[f32], NetworkError> {
        match &self.storage {
            Storage::Host(v) => Ok(v),
            #[cfg(feature = "cuda")]
            Storage::Pinned(p) => p.as_slice().map_err(cuda_err("read pinned gradients")),
        }
    }

    fn values_mut(&mut self) -> Result<&mut [f32], NetworkError> {
        match &mut self.storage {
            Storage::Host(v) => Ok(v),
            #[cfg(feature = "cuda")]
            Storage::Pinned(p) => p.as_mut_slice().map_err(cuda_err("write pinned gradients")),
        }
    }

    fn check(&self, model: &mut TransformerLm) -> Result<(), NetworkError> {
        if self.layout != inventory(model) {
            return Err(NetworkError::InvalidConfig(
                "gradient inventory changed".into(),
            ));
        }
        Ok(())
    }

    pub fn next(&self) -> Option<usize> {
        (self.range.end < self.total).then_some(self.range.end)
    }
    pub fn pull(&mut self, model: &mut TransformerLm, start: usize) -> Result<(), NetworkError> {
        self.range = start..self.total.min(start + self.values()?.len());
        let range = self.range.clone();
        self.check(model)?;
        let host_only = self.host_only;
        let result = (|| {
            let mut rest = self.values_mut()?;
            let mut pos = 0;
            for p in model.params_mut().into_iter().filter(|p| !p.is_frozen()) {
                if host_only && p.is_on_device() {
                    continue;
                }
                if pos >= range.end {
                    break;
                }
                let begin = range.start.saturating_sub(pos);
                let end = p.len().min(range.end - pos);
                pos += p.len();
                if begin >= end {
                    continue;
                }
                let (dst, tail) = rest.split_at_mut(end - begin);
                rest = tail;
                #[cfg(feature = "cuda")]
                if let Some(d) = &mut p.device {
                    // A skipped block may still contain last step's gradient.
                    d.clear_grad()?;
                    let stream = d.context().stream.clone();
                    stream
                        .memcpy_dtoh(&d.negated_grad_mut().slice(begin..end), dst)
                        .map_err(cuda_err("gradient download"))?;
                    continue;
                }
                dst.copy_from_slice(&p.grad.data[begin..end]);
            }
            Ok(())
        })();
        // Drain already queued copies even when a later enqueue failed.
        result.and(synchronize(model))
    }

    /// Compute the global mean, with factors last_local_N / global_N.
    pub fn reduce(&mut self, other: &Self, factors: [f32; 2]) -> Result<(), NetworkError> {
        if self.range != other.range
            || self.layout != other.layout
            || self.host_only != other.host_only
            || factors.iter().any(|f| !f.is_finite() || *f <= 0.)
        {
            return Err(NetworkError::InvalidConfig(
                "incompatible gradient reduction".into(),
            ));
        }
        let n = self.range.len();
        self.values_mut()?[..n]
            .par_chunks_mut(32768)
            .zip(other.values()?.par_chunks(32768))
            .for_each(|(a, b)| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x = *x * factors[0] + *y * factors[1];
                }
            });
        Ok(())
    }

    pub fn push(&self, model: &mut TransformerLm) -> Result<(), NetworkError> {
        self.enqueue(
            model,
            #[cfg(feature = "cuda")]
            None,
        )
        .and(synchronize(model))
    }

    /// During the exchange, upload the preceding reduced bucket concurrently
    /// with the next disjoint download. Drain both streams before either pinned
    /// buffer may be reused. Release the extra stream before training resumes.
    #[cfg(feature = "cuda")]
    pub fn exchange(
        &mut self,
        model: &mut TransformerLm,
        start: usize,
        prev: &Self,
    ) -> Result<(), NetworkError> {
        if prev.range.end != start || prev.layout != self.layout || self.host_only {
            return Err(NetworkError::InvalidConfig("nonadjacent exchange".into()));
        }
        let upload = model
            .device
            .as_ref()
            .ok_or_else(|| NetworkError::InvalidConfig("missing device".into()))?
            .stream
            .context()
            .new_stream()
            .map_err(cuda_err("copy stream"))?;
        let result = prev
            .enqueue(model, Some(&upload))
            .and_then(|_| self.pull(model, start));
        result.and(upload.synchronize().map_err(cuda_err("finish upload")))
    }

    fn enqueue(
        &self,
        model: &mut TransformerLm,
        #[cfg(feature = "cuda")] alternate: Option<&std::sync::Arc<cudarc::driver::CudaStream>>,
    ) -> Result<(), NetworkError> {
        self.check(model)?;
        {
            let mut rest = self.values()?;
            let range = &self.range;
            let mut pos = 0;
            for p in model.params_mut().into_iter().filter(|p| !p.is_frozen()) {
                if self.host_only && p.is_on_device() {
                    continue;
                }
                if pos >= range.end {
                    break;
                }
                let begin = range.start.saturating_sub(pos);
                let end = p.len().min(range.end - pos);
                pos += p.len();
                if begin >= end {
                    continue;
                }
                let (src, tail) = rest.split_at(end - begin);
                rest = tail;
                #[cfg(feature = "cuda")]
                if let Some(d) = &mut p.device {
                    d.grad_beta();
                    let stream = alternate
                        .cloned()
                        .unwrap_or_else(|| d.context().stream.clone());
                    stream
                        .memcpy_htod(src, &mut d.negated_grad_mut().slice_mut(begin..end))
                        .map_err(cuda_err("gradient upload"))?;
                    continue;
                }
                p.grad.data[begin..end].copy_from_slice(src);
            }
            Ok(())
        }
    }
}

/// Surface deferred optimizer errors before acknowledging an update.
pub fn synchronize(model: &TransformerLm) -> Result<(), NetworkError> {
    model.synchronize()?;
    #[cfg(feature = "cuda")]
    if let Some(context) = &model.device {
        context.check()?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
pub fn describe(device: usize) -> Result<String, NetworkError> {
    use cudarc::driver::CudaContext;
    let count = CudaContext::device_count().map_err(cuda_err("device count"))?;
    if device >= count as usize {
        return Err(NetworkError::InvalidConfig(format!(
            "CUDA ordinal {device} outside 0..{count}"
        )));
    }
    let ctx = CudaContext::new(device).map_err(cuda_err("CUDA device"))?;
    let name = ctx.name().map_err(cuda_err("device name"))?;
    let uuid = ctx
        .uuid()
        .map_err(cuda_err("device UUID"))?
        .bytes
        .iter()
        .map(|b| format!("{:02x}", *b as u8))
        .collect::<String>();
    let (free, total) = ctx.mem_get_info().map_err(cuda_err("GPU memory"))?;
    Ok(format!(
        "GPU {device} {name} uuid={uuid} target={:?} free={}/{} MiB",
        crate::cuda_flash::device_arch(&ctx).map(|p| p.1),
        free >> 20,
        total >> 20
    ))
}

#[cfg(feature = "cuda")]
pub fn peak_reserved_bytes(device: usize) -> Result<u64, NetworkError> {
    crate::cuda_training::reserved_high_water(device)
}

/// Broadcast a fresh host snapshot at a phase boundary. Explicitly download
/// moments too. Cloning a device model would retain the original context.
pub fn host_snapshot(model: &mut TransformerLm) -> Result<TransformerLm, NetworkError> {
    #[cfg(feature = "cuda")]
    if model.device.is_some() {
        model.sync_from_device()?;
        for p in model.params_mut() {
            p.moments()?;
        }
        let context = model.device.take();
        let mirrors: Vec<_> = model
            .params_mut()
            .into_iter()
            .map(|p| p.device.take())
            .collect();
        let host = model.clone();
        for (p, mirror) in model.params_mut().into_iter().zip(mirrors) {
            p.device = mirror;
        }
        model.device = context;
        return Ok(host);
    }
    Ok(model.clone())
}

#[cfg(feature = "nccl")]
pub mod nccl {
    use super::*;
    use cudarc::nccl::ReduceOp;
    pub use cudarc::nccl::{Comm, Id};

    pub fn available() -> bool {
        // SAFETY: ask the same dynamic loader used by all cudarc NCCL calls.
        unsafe { cudarc::nccl::sys::is_culib_present() }
    }

    pub fn id() -> Result<Id, NetworkError> {
        if !available() {
            return Err(NetworkError::Cuda("NCCL library unavailable".into()));
        }
        Id::new().map_err(|e| NetworkError::Cuda(format!("NCCL ID: {e:?}")))
    }

    pub fn connect(model: &TransformerLm, rank: usize, id: Id) -> Result<Comm, NetworkError> {
        let context = model
            .device
            .as_ref()
            .ok_or_else(|| NetworkError::InvalidConfig("NCCL requires CUDA".into()))?;
        Comm::from_rank(context.stream.clone(), rank, 2, id)
            .map_err(|e| NetworkError::Cuda(format!("NCCL connect: {e:?}")))
    }

    /// Call on both workers in identical inventory order, after rescaling
    /// gradients to global units. Host parameters travel via GradientBuffer.
    pub fn sum(model: &mut TransformerLm, comm: &Comm) -> Result<(), NetworkError> {
        for p in model.params_mut().into_iter().filter(|p| !p.is_frozen()) {
            if let Some(d) = &mut p.device {
                d.clear_grad()?;
                comm.all_reduce_in_place(d.negated_grad_mut(), &ReduceOp::Sum)
                    .map_err(|e| NetworkError::Cuda(format!("NCCL gradient sum: {e:?}")))?;
            }
        }
        synchronize(model)
    }
}

/// Small deterministic slices of every tensor for untimed cross-run audits.
pub fn samples(
    model: &mut TransformerLm,
    grad: bool,
    scale: f32,
) -> Result<Vec<f32>, NetworkError> {
    let mut result = Vec::new();
    for p in model.params_mut().into_iter().filter(|p| !p.is_frozen()) {
        let n = p.len().min(128);
        let start = (p.len() - n) / 2;
        let range = start..start + n;
        #[cfg(feature = "cuda")]
        if let Some(d) = &mut p.device {
            let stream = d.context().stream.clone();
            let mut v = if grad {
                d.clear_grad()?;
                stream.clone_dtoh(&d.negated_grad_mut().slice(range))
            } else {
                stream.clone_dtoh(&d.value().slice(range))
            }
            .map_err(cuda_err("audit download"))?;
            if grad {
                for x in &mut v {
                    *x *= -scale;
                }
            }
            result.extend(v);
            continue;
        }
        if grad {
            result.extend(p.grad.data[range].iter().map(|x| *x * scale));
        } else {
            result.extend_from_slice(&p.value.data[range]);
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn balance_uses_whole_windows_on_both_devices() {
        let split = |n, first, times: [u64; 2]| {
            balanced_split(n, first, times.map(std::time::Duration::from_millis))
        };
        assert_eq!(split(8, 4, [300, 500]), 5);
        assert_eq!(split(4, 2, [900, 200]), 1);
        assert_eq!(split(4, 2, [200, 900]), 3);
        assert_eq!(split(2, 1, [1, 2000]), 1);
        assert_eq!(split(1, 1, [100, 0]), 1);
        assert_eq!(split(8, 4, [400, 460]), 4);
    }
}
