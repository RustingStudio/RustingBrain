//! Gated DeltaNet on the device: the training forward of
//! [`GatedDeltaNet`](crate::gated_delta::GatedDeltaNet), FP32 throughout.
//!
//! The projections are cuBLAS GEMMs; everything between them is a kernel from
//! [`crate::cuda_gated_delta`]. `gdn_chunk_prepare` solves every chunk's
//! triangle in parallel, then `gdn_chunk_scan` carries the state across chunks
//! in one launch, a block per (sequence, head, tile of value columns).
//!
//! The training path copies the weights out of their device parameters with
//! [`DeviceGatedDelta::from_params`] and adds the gradients back with
//! [`DeviceGatedDelta::accumulate_into`]; [`DeviceGatedDelta::upload`] is the
//! tests' way in from a host layer.

// `upload` and the layout-taking forward are reached from the tests only.
#![cfg_attr(not(test), allow(dead_code))]

use crate::batch::Layout;
use crate::cuda_gated_delta::{GdnKernels, kernels};
use crate::cuda_training::{cfg, cuda_err};
use crate::gated_delta::{GatedDeltaConfig, GatedDeltaNet};
use crate::gpu_model::{Act, Gpu, device_of_mut};
use crate::gpu_transformer::{
    DeviceParam, act_lhs_transposed, act_plain, act_rhs_transposed, gemm_lhs_transposed,
    gemm_plain, gemm_rhs_transposed,
};
use crate::network::NetworkError;
use crate::param::{Linear, Param};
use cudarc::driver::{CudaSlice, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

/// Threads per block of the chunk kernels.
const CHUNK_THREADS: u32 = 256;
/// Value columns per block of the scan and the state gradient pass.
const VALUE_TILE: usize = 16;
/// Blocks of `gdn_chunk_backward`; they stride over the (sequence, head,
/// chunk) items, so this bounds the scratch, not the work.
const BACKWARD_BLOCKS: usize = 224;
/// The default dynamic shared memory limit, which `gdn_chunk_prepare` stays under.
const SHARED_LIMIT: usize = 48 * 1024;
/// `RmsNorm` epsilon of the output norm, as the host layer builds it.
const NORM_EPS: f32 = 1e-6;

/// One layer's weights in FP32 device buffers, row-major as on the host.
pub(crate) struct DeviceGatedDelta {
    reuse_intermediates: bool,
    /// Optional BF16 QKV/output operands. The recurrence stays FP32.
    pub(crate) projected: Option<[Act; 2]>,
    /// Optional BF16 projection shared by gate-down, write and decay.
    controls: Option<Act>,
    pub(crate) config: GatedDeltaConfig,
    pub(crate) d_model: usize,
    /// `W_q | W_k | W_v` stacked by rows, `[2 H d_k + H d_v, d_model]`.
    pub(crate) qkv: CudaSlice<f32>,
    pub(crate) decay: CudaSlice<f32>,
    pub(crate) write: CudaSlice<f32>,
    pub(crate) decay_bias: CudaSlice<f32>,
    pub(crate) decay_scale: CudaSlice<f32>,
    pub(crate) conv: CudaSlice<f32>,
    pub(crate) gate_down: CudaSlice<f32>,
    pub(crate) gate_up: CudaSlice<f32>,
    pub(crate) norm: CudaSlice<f32>,
    pub(crate) output: CudaSlice<f32>,
}

/// Release the projected output as soon as the residual has consumed it.
pub(crate) type GatedDeltaForward = (CudaSlice<f32>, GatedDeltaActivations);

/// What one forward leaves behind for the backward pass.
pub(crate) struct GatedDeltaActivations {
    // The autotuned SGD path trades memory for reuse. Spark keeps the
    // narrower replay path so the optimizer and the long groups still fit.
    saved: Option<Box<SavedProjections>>,
    /// `q | k | v` before the convolution. The backward recomputes the
    /// convolution output from it.
    pub(crate) pre: CudaSlice<f32>,
    pub(crate) q: CudaSlice<f32>,
    pub(crate) q_norms: CudaSlice<f32>,
    pub(crate) k: CudaSlice<f32>,
    pub(crate) k_norms: CudaSlice<f32>,
    /// `[rows, H]`, zero on padding rows.
    pub(crate) beta: CudaSlice<f32>,
    pub(crate) log_alpha: CudaSlice<f32>,
    pub(crate) decay_logit: CudaSlice<f32>,
    /// One per (sequence, head, chunk), `C` rows each: see `gdn_chunk_prepare`.
    pub(crate) u: CudaSlice<f32>,
    pub(crate) w: CudaSlice<f32>,
    pub(crate) m: CudaSlice<f32>,
    pub(crate) cum: CudaSlice<f32>,
    /// `chunks + 1` states per (sequence, head): the state entering each chunk,
    /// then the final state.
    pub(crate) states: CudaSlice<f32>,
    /// The recurrence output; the backward recomputes the norm and gate
    /// from it and `gate_hidden` rather than keep four more `[rows, H d_v]`.
    pub(crate) o: CudaSlice<f32>,
    pub(crate) gate_hidden: CudaSlice<f32>,
    pub(crate) valid: CudaSlice<i32>,
    /// A carried chunk's convolution history, `[sequences, conv_size - 1,
    /// width]`, which the backward joins ahead of `pre` again.
    pub(crate) tail: Option<CudaSlice<f32>>,
    /// For a batch with invalid rows between valid ones, the rows each
    /// row's convolution reads (see `gdn_conv_sources`), over the joined
    /// layout when there is a `tail`.
    pub(crate) sources: Option<CudaSlice<i32>>,
}

struct SavedProjections {
    inputs: [Act; 2],
    gate: (
        CudaSlice<f32>,
        CudaSlice<f32>,
        CudaSlice<f32>,
        CudaSlice<f32>,
    ),
    convolution: Option<(CudaSlice<f32>, CudaSlice<f32>)>,
}

/// Where a carried chunk starts: per sequence then head, each `S` as `d_v x d_k`;
/// per sequence, the last `conv_size - 1` pre-convolution rows.
pub(crate) struct Carried<'h> {
    pub(crate) heads: &'h [f32],
    pub(crate) tail: &'h [f32],
}

/// Where the chunk kernels find a chunk: sequences, rows per sequence, `C`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ChunkShape {
    pub(crate) sequences: usize,
    pub(crate) seq_len: usize,
    pub(crate) chunk: usize,
    pub(crate) heads: usize,
    pub(crate) key_dim: usize,
    pub(crate) value_dim: usize,
}

impl ChunkShape {
    pub(crate) fn chunks(&self) -> usize {
        self.seq_len.div_ceil(self.chunk)
    }

    fn full_scan(&self) -> bool {
        self.chunk == 64
            && matches!((self.key_dim, self.value_dim), (32, 96) | (64, 128))
            && VALUE_TILE == 16
            && self.seq_len.is_multiple_of(64)
    }

    fn blocks(&self) -> usize {
        self.sequences * self.heads * self.chunks()
    }
}

fn blocks(count: usize, shared: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (count as u32, 1, 1),
        block_dim: (CHUNK_THREADS, 1, 1),
        shared_mem_bytes: shared as u32,
    }
}

/// The kernel launches, so the forward reads as a list of operations.
pub(crate) struct Gdn<'a> {
    pub(crate) gpu: Gpu<'a>,
    pub(crate) kernels: Arc<GdnKernels>,
}

impl<'a> Gdn<'a> {
    pub(crate) fn new(
        context: &'a Arc<crate::gpu_transformer::GpuContext>,
    ) -> Result<Self, NetworkError> {
        let kernels = kernels(context.device, context.stream.context())?;
        Ok(Self {
            gpu: Gpu { context },
            kernels,
        })
    }

    /// `x . weight^T` for a `[out_features, in_features]` weight.
    fn project<X: DevicePtr<f32>>(
        &self,
        weight: &CudaSlice<f32>,
        out_features: usize,
        in_features: usize,
        x: &X,
        rows: usize,
    ) -> Result<CudaSlice<f32>, NetworkError> {
        let mut out = self.gpu.uninit(rows * out_features)?;
        let _timer = crate::gpu_transformer::fp8_profile::section(
            &self.gpu.context.stream,
            "gdn_project_fwd",
        );
        gemm_rhs_transposed(
            self.gpu.context,
            x,
            in_features,
            weight,
            in_features,
            &mut out,
            out_features,
            rows,
            out_features,
            in_features,
            1.0f32,
            0.0f32,
        )?;
        Ok(out)
    }

    fn controls(
        &self,
        w: &Act,
        x: &Act,
        rows: usize,
        d: usize,
        heads: usize,
    ) -> Result<[CudaSlice<f32>; 3], NetworkError> {
        let joined = self.project_narrow(w, 64, d, x, rows)?;
        let mut hidden = self.gpu.uninit(rows * 32)?;
        let mut write = self.gpu.uninit(rows * heads)?;
        let mut decay = self.gpu.uninit(rows * heads)?;
        unsafe {
            self.gpu
                .context
                .stream
                .launch_builder(&self.kernels.split_controls)
                .arg(&mut hidden)
                .arg(&mut write)
                .arg(&mut decay)
                .arg(&joined)
                .arg(&(rows as i32))
                .arg(&(heads as i32))
                .launch(cfg(rows * 64))
                .map_err(cuda_err("split GDN controls"))?;
        }
        Ok([hidden, write, decay])
    }

    /// The small projections use BF16 products with FP32 outputs. The
    /// three weight gradients stay separate for the optimizer and freezing.
    fn controls_backward(
        &self,
        weights: &Act,
        grads: &mut DeviceGatedDelta,
        input: &Act,
        dy: [&CudaSlice<f32>; 3],
        dx: &mut CudaSlice<f32>,
        rows: usize,
    ) -> Result<(), NetworkError> {
        let ctx = self.gpu.context;
        let _timer = crate::gpu_transformer::fp8_profile::section(&ctx.stream, "gdn_project_bwd");
        let d = grads.d_model;
        let mut grad = self.gpu.act(rows * 64, true)?;
        unsafe {
            ctx.stream
                .launch_builder(&self.kernels.join_controls)
                .arg(grad.destination())
                .arg(dy[0])
                .arg(dy[1])
                .arg(dy[2])
                .arg(&(rows as i32))
                .arg(&(grads.config.n_heads as i32))
                .launch(cfg(rows * 64))
                .map_err(cuda_err("join GDN controls"))?;
        }
        let mut dw = self.gpu.uninit(64 * d)?;
        act_lhs_transposed(
            ctx,
            &grad.all(),
            64,
            &input.all(),
            d,
            true,
            false,
            &mut dw,
            d,
            rows,
            64,
            d,
            1.,
            0.,
        )?;
        let mut offset = 0;
        for out in [&mut grads.gate_down, &mut grads.write, &mut grads.decay] {
            let end = offset + out.len();
            self.gpu
                .axpby_view(out, &dw.slice(offset..end), out.len(), 1., 1.)?;
            offset = end;
        }
        act_plain(
            ctx,
            &grad.all(),
            64,
            &weights.all(),
            d,
            true,
            false,
            dx,
            d,
            rows,
            d,
            64,
            1.,
            0.,
        )
    }

    fn project_large(
        &self,
        weight: &CudaSlice<f32>,
        packed: Option<&Act>,
        units: usize,
        inner: usize,
        x: &CudaSlice<f32>,
        rows: usize,
    ) -> Result<CudaSlice<f32>, NetworkError> {
        let Some(w) = packed else {
            return self.project(weight, units, inner, x, rows);
        };
        let x = self.gpu.narrowed(&x.slice(..), rows * inner, true)?;
        self.project_narrow(w, units, inner, &x, rows)
    }

    fn project_narrow(
        &self,
        w: &Act,
        units: usize,
        inner: usize,
        x: &Act,
        rows: usize,
    ) -> Result<CudaSlice<f32>, NetworkError> {
        let ctx = self.gpu.context;
        let _timer = crate::gpu_transformer::fp8_profile::section(&ctx.stream, "gdn_project_fwd");
        let mut out = self.gpu.uninit(rows * units)?;
        act_rhs_transposed(
            ctx,
            &x.all(),
            inner,
            &w.all(),
            inner,
            true,
            false,
            &mut out,
            units,
            rows,
            units,
            inner,
            1.,
            0.,
        )?;
        Ok(out)
    }

    /// Forward only writes SiLU. During backward we keep the convolution
    /// and recompute SiLU from the first requested channel to the end.
    #[allow(clippy::too_many_arguments)]
    fn conv_silu(
        &self,
        pre: &CudaSlice<f32>,
        taps: &CudaSlice<f32>,
        rows: usize,
        channels: usize,
        ntaps: usize,
        seq_len: usize,
        backward_from: Option<usize>,
    ) -> Result<(CudaSlice<f32>, CudaSlice<f32>), NetworkError> {
        let n = rows * channels;
        let first = backward_from.unwrap_or(0);
        let save = backward_from.is_some();
        let mut conv = self.gpu.uninit(if save { n } else { 1 })?;
        let mut act = self.gpu.uninit(rows * (channels - first))?;
        let dims = [rows, channels, ntaps, seq_len, usize::from(save), first].map(|v| v as i32);
        unsafe {
            let mut b = self
                .gpu
                .context
                .stream
                .launch_builder(&self.kernels.conv_silu);
            b.arg(&mut conv).arg(&mut act).arg(pre).arg(taps);
            dims.iter().for_each(|d| {
                b.arg(d);
            });
            b.launch(cfg(n)).map_err(cuda_err("gdn_conv_silu"))?;
        }
        Ok((conv, act))
    }

    /// `grad_pre`, and `grad_taps += ...`, from the gradient after SiLU.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn conv_silu_backward(
        &self,
        grad_act: &CudaSlice<f32>,
        conv: &CudaSlice<f32>,
        pre: &CudaSlice<f32>,
        taps: &CudaSlice<f32>,
        grad_taps: &mut CudaSlice<f32>,
        rows: usize,
        channels: usize,
        ntaps: usize,
        seq_len: usize,
    ) -> Result<CudaSlice<f32>, NetworkError> {
        let n = rows * channels;
        debug_assert_eq!(conv.len(), n);
        let mut grad_pre = self.gpu.uninit(n)?;
        if ntaps == 4 && channels.is_multiple_of(32) && rows >= 256 {
            // Eight warps cover R rows each, including the final short stripe.
            const R: usize = 4;
            let stripes = rows.div_ceil(8 * R);
            let grid = (channels / 32) * stripes;
            let mut partial = self.gpu.uninit(channels * 4 * stripes)?;
            unsafe {
                self.gpu
                    .context
                    .stream
                    .launch_builder(&self.kernels.conv_backward4)
                    .arg(&mut grad_pre)
                    .arg(&mut partial)
                    .arg(grad_act)
                    .arg(conv)
                    .arg(pre)
                    .arg(taps)
                    .arg(&(rows as i32))
                    .arg(&(channels as i32))
                    .arg(&(seq_len as i32))
                    .launch(blocks(grid, 0))
            }
            .map_err(cuda_err("gdn_conv_backward4"))?;
            unsafe {
                self.gpu
                    .context
                    .stream
                    .launch_builder(&self.kernels.conv_reduce4)
                    .arg(grad_taps)
                    .arg(&partial)
                    .arg(&(channels as i32))
                    .arg(&(stripes as i32))
                    .launch(cfg(channels * 4))
            }
            .map_err(cuda_err("gdn_conv_reduce4"))?;
            return Ok(grad_pre);
        }
        let dims = [rows, channels, ntaps, seq_len].map(|v| v as i32);
        unsafe {
            let mut b = self
                .gpu
                .context
                .stream
                .launch_builder(&self.kernels.conv_silu_backward);
            b.arg(&mut grad_pre).arg(grad_act).arg(conv).arg(taps);
            dims.iter().for_each(|d| {
                b.arg(d);
            });
            b.launch(cfg(n))
                .map_err(cuda_err("gdn_conv_silu_backward"))?;
            let striped = ntaps == 4 && rows >= 256;
            let (kernel, launch) = if striped {
                (&self.kernels.conv_taps4, blocks(channels.div_ceil(32), 0))
            } else {
                (&self.kernels.conv_taps_backward, cfg(channels * ntaps))
            };
            let mut b = self.gpu.context.stream.launch_builder(kernel);
            b.arg(grad_taps).arg(grad_act).arg(conv).arg(pre);
            dims.iter().for_each(|d| {
                b.arg(d);
            });
            b.launch(launch)
                .map_err(cuda_err("gdn_conv_taps_backward"))?;
        }
        Ok(grad_pre)
    }

    /// Per row, the rows its convolution reads: the valid rows before it in
    /// its sequence, `keep` history rows first, as the host's masked
    /// convolution does.
    fn conv_sources(
        &self,
        valid: &CudaSlice<i32>,
        sequences: usize,
        len: usize,
        keep: usize,
        ntaps: usize,
    ) -> Result<CudaSlice<i32>, NetworkError> {
        if ntaps > 16 {
            return Err(NetworkError::InvalidConfig(format!(
                "a masked device convolution takes at most 16 taps, not {ntaps}"
            )));
        }
        let mut sources = self
            .gpu
            .context
            .stream
            .alloc_zeros::<i32>(sequences * len * ntaps)
            .map_err(cuda_err("device allocation"))?;
        let dims = [sequences, len, keep, ntaps].map(|v| v as i32);
        unsafe {
            let mut b = self
                .gpu
                .context
                .stream
                .launch_builder(&self.kernels.conv_sources);
            b.arg(&mut sources).arg(valid);
            dims.iter().for_each(|d| {
                b.arg(d);
            });
            b.launch(cfg(sequences))
                .map_err(cuda_err("gdn_conv_sources"))?;
        }
        Ok(sources)
    }

    /// [`Gdn::conv_silu`], or over `sources` when there are any.
    #[allow(clippy::too_many_arguments)]
    fn conv_silu_at(
        &self,
        pre: &CudaSlice<f32>,
        taps: &CudaSlice<f32>,
        rows: usize,
        channels: usize,
        ntaps: usize,
        seq_len: usize,
        sources: Option<&CudaSlice<i32>>,
        backward_from: Option<usize>,
    ) -> Result<(CudaSlice<f32>, CudaSlice<f32>), NetworkError> {
        let Some(sources) = sources else {
            return self.conv_silu(pre, taps, rows, channels, ntaps, seq_len, backward_from);
        };
        let n = rows * channels;
        let mut conv = self.gpu.uninit(n)?;
        let mut act = self.gpu.uninit(n)?;
        let dims = [rows, channels, ntaps].map(|v| v as i32);
        unsafe {
            let mut b = self
                .gpu
                .context
                .stream
                .launch_builder(&self.kernels.conv_silu_indexed);
            b.arg(&mut conv)
                .arg(&mut act)
                .arg(pre)
                .arg(taps)
                .arg(sources);
            dims.iter().for_each(|d| {
                b.arg(d);
            });
            b.launch(cfg(n))
                .map_err(cuda_err("gdn_conv_silu_indexed"))?;
        }
        Ok((conv, act))
    }

    /// [`Gdn::conv_silu_backward`], or over `sources` when there are any.
    #[allow(clippy::too_many_arguments)]
    fn conv_silu_backward_at(
        &self,
        grad_act: &CudaSlice<f32>,
        conv: &CudaSlice<f32>,
        pre: &CudaSlice<f32>,
        taps: &CudaSlice<f32>,
        grad_taps: &mut CudaSlice<f32>,
        rows: usize,
        channels: usize,
        ntaps: usize,
        seq_len: usize,
        sources: Option<&CudaSlice<i32>>,
    ) -> Result<CudaSlice<f32>, NetworkError> {
        let Some(sources) = sources else {
            return self.conv_silu_backward(
                grad_act, conv, pre, taps, grad_taps, rows, channels, ntaps, seq_len,
            );
        };
        let n = rows * channels;
        debug_assert_eq!(conv.len(), n);
        let mut grad_pre = self.gpu.zeros(n)?;
        let dims = [rows, channels, ntaps].map(|v| v as i32);
        unsafe {
            let stream = &self.gpu.context.stream;
            let mut b = stream.launch_builder(&self.kernels.conv_silu_backward_indexed);
            b.arg(&mut grad_pre)
                .arg(grad_act)
                .arg(conv)
                .arg(taps)
                .arg(sources);
            dims.iter().for_each(|d| {
                b.arg(d);
            });
            b.launch(cfg(n))
                .map_err(cuda_err("gdn_conv_silu_backward_indexed"))?;
            let mut b = stream.launch_builder(&self.kernels.conv_taps_backward_indexed);
            b.arg(grad_taps)
                .arg(grad_act)
                .arg(conv)
                .arg(pre)
                .arg(sources);
            dims.iter().for_each(|d| {
                b.arg(d);
            });
            b.launch(cfg(channels * ntaps))
                .map_err(cuda_err("gdn_conv_taps_backward_indexed"))?;
        }
        Ok(grad_pre)
    }

    /// `(out, norms)`: heads of `dim` columns at `offset` of rows `stride` wide,
    /// L2-normed into a packed `[rows, heads * dim]`.
    pub(crate) fn l2norm(
        &self,
        input: &CudaSlice<f32>,
        rows: usize,
        heads: usize,
        dim: usize,
        stride: usize,
        offset: usize,
    ) -> Result<(CudaSlice<f32>, CudaSlice<f32>), NetworkError> {
        let mut out = self.gpu.uninit(rows * heads * dim)?;
        let mut norms = self.gpu.uninit(rows * heads)?;
        let dims = [rows, heads, dim, stride, offset].map(|v| v as i32);
        unsafe {
            let mut b = self.gpu.context.stream.launch_builder(&self.kernels.l2norm);
            b.arg(&mut out).arg(&mut norms).arg(input);
            dims.iter().for_each(|d| {
                b.arg(d);
            });
            b.launch(cfg(rows * heads * 32))
                .map_err(cuda_err("gdn_l2norm"))?;
        }
        Ok((out, norms))
    }

    /// Writes the input gradient into `grad_in`'s columns at `offset`, rows
    /// `stride` wide, leaving its other columns alone.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn l2norm_backward(
        &self,
        grad_in: &mut CudaSlice<f32>,
        out: &CudaSlice<f32>,
        norms: &CudaSlice<f32>,
        grad_out: &CudaSlice<f32>,
        rows: usize,
        heads: usize,
        dim: usize,
        stride: usize,
        offset: usize,
    ) -> Result<(), NetworkError> {
        let dims = [rows, heads, dim, stride, offset].map(|v| v as i32);
        unsafe {
            let mut b = self
                .gpu
                .context
                .stream
                .launch_builder(&self.kernels.l2norm_backward);
            b.arg(grad_in).arg(out).arg(norms).arg(grad_out);
            dims.iter().for_each(|d| {
                b.arg(d);
            });
            b.launch(cfg(rows * heads * 32))
                .map_err(cuda_err("gdn_l2norm_backward"))?;
        }
        Ok(())
    }

    /// `[beta, log_alpha, decay_logit]` from the two gate logits.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gates(
        &self,
        write_logit: &CudaSlice<f32>,
        decay_raw: &CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        scale: &CudaSlice<f32>,
        valid: &CudaSlice<i32>,
        rows: usize,
        heads: usize,
    ) -> Result<[CudaSlice<f32>; 3], NetworkError> {
        let n = rows * heads;
        let (mut beta, mut log_alpha, mut decay_logit) = (
            self.gpu.uninit(n)?,
            self.gpu.uninit(n)?,
            self.gpu.uninit(n)?,
        );
        let dims = [rows, heads].map(|v| v as i32);
        unsafe {
            let mut b = self.gpu.context.stream.launch_builder(&self.kernels.gates);
            b.arg(&mut beta)
                .arg(&mut log_alpha)
                .arg(&mut decay_logit)
                .arg(write_logit)
                .arg(decay_raw)
                .arg(bias)
                .arg(scale)
                .arg(valid)
                .arg(&dims[0])
                .arg(&dims[1]);
            b.launch(cfg(n)).map_err(cuda_err("gdn_gates"))?;
        }
        Ok([beta, log_alpha, decay_logit])
    }

    /// `(grad_write_logit, grad_decay_raw)`; adds into `grad_bias` and
    /// `grad_scale`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gates_backward(
        &self,
        grad_beta: &CudaSlice<f32>,
        grad_log_alpha: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        log_alpha: &CudaSlice<f32>,
        decay_logit: &CudaSlice<f32>,
        scale: &CudaSlice<f32>,
        valid: &CudaSlice<i32>,
        grad_bias: &mut CudaSlice<f32>,
        grad_scale: &mut CudaSlice<f32>,
        rows: usize,
        heads: usize,
    ) -> Result<(CudaSlice<f32>, CudaSlice<f32>), NetworkError> {
        let n = rows * heads;
        let (mut grad_write, mut grad_decay) = (self.gpu.uninit(n)?, self.gpu.uninit(n)?);
        let dims = [rows, heads].map(|v| v as i32);
        unsafe {
            let mut b = self
                .gpu
                .context
                .stream
                .launch_builder(&self.kernels.gates_backward);
            b.arg(&mut grad_write)
                .arg(&mut grad_decay)
                .arg(grad_bias)
                .arg(grad_scale)
                .arg(grad_beta)
                .arg(grad_log_alpha)
                .arg(beta)
                .arg(log_alpha)
                .arg(decay_logit)
                .arg(scale)
                .arg(valid)
                .arg(&dims[0])
                .arg(&dims[1]);
            b.launch(cfg(n)).map_err(cuda_err("gdn_gates_backward"))?;
        }
        Ok((grad_write, grad_decay))
    }

    /// `(gated, normed, gate, inv_rms)` over `[rows, heads * dim]`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn out_norm_gate(
        &self,
        o: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        gate_logit: &CudaSlice<f32>,
        rows: usize,
        heads: usize,
        dim: usize,
    ) -> Result<
        (
            CudaSlice<f32>,
            CudaSlice<f32>,
            CudaSlice<f32>,
            CudaSlice<f32>,
        ),
        NetworkError,
    > {
        let n = rows * heads * dim;
        let (mut gated, mut normed, mut gate) = (
            self.gpu.uninit(n)?,
            self.gpu.uninit(n)?,
            self.gpu.uninit(n)?,
        );
        let mut inv_rms = self.gpu.uninit(rows * heads)?;
        let dims = [rows, heads, dim].map(|v| v as i32);
        unsafe {
            let mut b = self
                .gpu
                .context
                .stream
                .launch_builder(&self.kernels.out_norm_gate);
            b.arg(&mut gated)
                .arg(&mut normed)
                .arg(&mut gate)
                .arg(&mut inv_rms)
                .arg(o)
                .arg(weight)
                .arg(gate_logit)
                .arg(&dims[0])
                .arg(&dims[1])
                .arg(&dims[2])
                .arg(&NORM_EPS)
                .arg(&0i32);
            b.launch(cfg(rows * heads * 32))
                .map_err(cuda_err("gdn_out_norm_gate"))?;
        }
        Ok((gated, normed, gate, inv_rms))
    }

    /// Forward has no use for the FP32 intermediates. The next consumer
    /// already requires the BF16 copy of the gated input.
    fn gated_operand(
        &self,
        o: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        logit: &CudaSlice<f32>,
        rows: usize,
        heads: usize,
        dim: usize,
    ) -> Result<Act, NetworkError> {
        let mut gated = self.gpu.act(rows * heads * dim, true)?;
        let unused = 0u64;
        unsafe {
            self.gpu
                .context
                .stream
                .launch_builder(&self.kernels.out_norm_gate)
                .arg(gated.destination())
                .arg(&unused)
                .arg(&unused)
                .arg(&unused)
                .arg(o)
                .arg(weight)
                .arg(logit)
                .arg(&(rows as i32))
                .arg(&(heads as i32))
                .arg(&(dim as i32))
                .arg(&NORM_EPS)
                .arg(&1i32)
                .launch(cfg(rows * heads * 32))
        }
        .map_err(cuda_err("gdn_out_norm_gate operand"))?;
        Ok(gated)
    }

    /// `(grad_o, grad_gate_logit)`; adds into `grad_weight`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn out_norm_gate_backward(
        &self,
        grad_gated: &CudaSlice<f32>,
        o: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        normed: &CudaSlice<f32>,
        inv_rms: &CudaSlice<f32>,
        grad_weight: &mut CudaSlice<f32>,
        rows: usize,
        heads: usize,
        dim: usize,
    ) -> Result<(CudaSlice<f32>, CudaSlice<f32>), NetworkError> {
        let n = rows * heads * dim;
        let (mut grad_o, mut grad_gate) = (self.gpu.uninit(n)?, self.gpu.uninit(n)?);
        let dims = [rows, heads, dim].map(|v| v as i32);
        unsafe {
            let mut b = self
                .gpu
                .context
                .stream
                .launch_builder(&self.kernels.out_norm_gate_backward);
            b.arg(&mut grad_o)
                .arg(&mut grad_gate)
                .arg(grad_weight)
                .arg(grad_gated)
                .arg(o)
                .arg(weight)
                .arg(gate)
                .arg(normed)
                .arg(inv_rms)
                .arg(&dims[0])
                .arg(&dims[1])
                .arg(&dims[2]);
            b.launch(LaunchConfig {
                grid_dim: ((rows * heads).div_ceil(8).min(BACKWARD_BLOCKS) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: (dim * 4) as u32,
            })
            .map_err(cuda_err("gdn_out_norm_gate_backward"))?;
        }
        Ok((grad_o, grad_gate))
    }

    /// `(u, w, m, cum)` for every chunk. `v` is read from `act` at column
    /// `v_offset` of rows `v_stride` wide.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn chunk_prepare(
        &self,
        shape: ChunkShape,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        act: &CudaSlice<f32>,
        v_offset: usize,
        v_stride: usize,
        beta: &CudaSlice<f32>,
        log_alpha: &CudaSlice<f32>,
    ) -> Result<
        (
            CudaSlice<f32>,
            CudaSlice<f32>,
            CudaSlice<f32>,
            CudaSlice<f32>,
        ),
        NetworkError,
    > {
        let _timer =
            crate::gpu_transformer::fp8_profile::section(&self.gpu.context.stream, "gdn_prepare");
        if (shape.chunk, shape.key_dim, shape.value_dim) == (64, 64, 128) {
            crate::gpu_transformer::fp8_profile::tiles(
                "gdn_prepare",
                shape.sequences,
                shape.seq_len,
                shape.heads,
                shape.key_dim,
            );
        }
        let c = shape.chunk;
        // The 64-row kernel uses a separate shared inverse for independent columns.
        let shared = (c * c + 2 * c + if c == 64 { 64 * 64 } else { 0 }) * 4;
        if shared > SHARED_LIMIT {
            return Err(NetworkError::UnsupportedCuda(format!(
                "a Gated DeltaNet chunk of {c} rows needs {shared} bytes of shared memory"
            )));
        }
        let count = shape.blocks();
        let mut u = self.gpu.uninit(count * c * shape.value_dim)?;
        let mut w = self.gpu.uninit(count * c * shape.key_dim)?;
        let mut m = self.gpu.uninit(count * c * c)?;
        let mut cum = self.gpu.uninit(count * c)?;
        let v = act.slice(v_offset..);
        let dims = [
            shape.heads,
            shape.key_dim,
            shape.value_dim,
            shape.seq_len,
            c,
            shape.chunks(),
        ]
        .map(|v| v as i32);
        let ldv = v_stride as i32;
        unsafe {
            let mut b = self
                .gpu
                .context
                .stream
                .launch_builder(&self.kernels.chunk_prepare);
            b.arg(&mut u)
                .arg(&mut w)
                .arg(&mut m)
                .arg(&mut cum)
                .arg(q)
                .arg(k)
                .arg(&v)
                .arg(&ldv)
                .arg(beta)
                .arg(log_alpha);
            dims.iter().for_each(|d| {
                b.arg(d);
            });
            b.launch(blocks(count, shared))
                .map_err(cuda_err("gdn_chunk_prepare"))?;
        }
        Ok((u, w, m, cum))
    }

    // Keep host scratch, grid sizing and the specialized scan kernels in
    // agreement. All other shapes and devices keep the generic value tile.
    fn value_tile(&self, shape: ChunkShape) -> usize {
        if self.kernels.sm120
            && matches!(
                (shape.heads, shape.key_dim, shape.value_dim, shape.chunk),
                (10 | 16, 64, 128, 64)
            )
        {
            32
        } else {
            VALUE_TILE.min(shape.value_dim)
        }
    }

    /// `(o, states)`: the scan over chunks, first to last.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn chunk_scan(
        &self,
        shape: ChunkShape,
        u: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        m: &CudaSlice<f32>,
        cum: &CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        valid: &CudaSlice<i32>,
        initial: Option<&[f32]>,
    ) -> Result<(CudaSlice<f32>, CudaSlice<f32>), NetworkError> {
        let _timer =
            crate::gpu_transformer::fp8_profile::section(&self.gpu.context.stream, "gdn_scan");
        let (heads, dk, dv, c) = (shape.heads, shape.key_dim, shape.value_dim, shape.chunk);
        let chunks = shape.chunks();
        let pairs = shape.sequences * heads;
        let rows = shape.sequences * shape.seq_len;
        let mut o = self.gpu.uninit(rows * heads * dv)?;
        // Slot 0 of each (sequence, head) is the state its first chunk reads.
        // Only those slots cross PCIe; the rest start at zero on the device.
        let mut states = self.gpu.zeros(pairs * (chunks + 1) * dv * dk)?;
        if let Some(initial) = initial {
            let size = dv * dk;
            for (pair, state) in initial.chunks(size).enumerate() {
                let start = pair * (chunks + 1) * size;
                self.gpu
                    .context
                    .stream
                    .memcpy_htod(state, &mut states.slice_mut(start..start + size))
                    .map_err(cuda_err("host to device copy"))?;
            }
        }
        let tile = self.value_tile(shape);
        let tiles = dv.div_ceil(tile);
        let dims = [heads, dk, dv, shape.seq_len, c, chunks, tile].map(|v| v as i32);
        unsafe {
            let mut b = self.gpu.context.stream.launch_builder(
                self.kernels
                    .chunk_scan_full
                    .as_ref()
                    .filter(|_| shape.full_scan())
                    .unwrap_or(&self.kernels.chunk_scan),
            );
            b.arg(&mut o)
                .arg(&mut states)
                .arg(u)
                .arg(w)
                .arg(m)
                .arg(cum)
                .arg(q)
                .arg(k)
                .arg(valid);
            dims.iter().for_each(|d| {
                b.arg(d);
            });
            let shared = (tile * (dk + 1) + c * tile + c) * 4;
            b.launch(blocks(pairs * tiles, shared))
                .map_err(cuda_err("gdn_chunk_scan"))?;
        }
        Ok((o, states))
    }

    /// `grad_weight += grad_out^T x` and `grad_in = grad_out . weight + keep * grad_in`
    /// for a `[out_features, in_features]` weight. A nonempty parts list
    /// provides the final training buffers. Return true only if written
    /// directly. Otherwise materialize the gradient in the scratch tensor.
    #[allow(clippy::too_many_arguments)]
    fn project_backward(
        &self,
        packed: Option<&Act>,
        weight: &CudaSlice<f32>,
        grad_weight: &mut CudaSlice<f32>,
        out_features: usize,
        in_features: usize,
        x: &CudaSlice<f32>,
        grad_out: &CudaSlice<f32>,
        rows: usize,
        grad_in: &mut CudaSlice<f32>,
        keep: f32,
        parts: &mut [&mut DeviceParam],
    ) -> Result<bool, NetworkError> {
        let _timer = crate::gpu_transformer::fp8_profile::section(
            &self.gpu.context.stream,
            "gdn_project_bwd",
        );
        let ctx = self.gpu.context;
        // The training caller allocates one fresh scratch buffer per
        // projection. Standalone callers can accumulate into an existing one.
        let beta = if parts.is_empty() { 1.0 } else { 0.0 };
        if let Some(w) = packed {
            let dy = self
                .gpu
                .narrowed(&grad_out.slice(..), rows * out_features, true)?;
            let x = self.gpu.narrowed(&x.slice(..), rows * in_features, true)?;
            if !parts.is_empty()
                && crate::gpu_transformer::spark_fp8::backward_pair(
                    ctx,
                    &w.all(),
                    &x.all(),
                    &dy.all(),
                    [None, None],
                    grad_in,
                    parts,
                    rows,
                    keep,
                )?
            {
                return Ok(true);
            }
            act_lhs_transposed(
                ctx,
                &dy.all(),
                out_features,
                &x.all(),
                in_features,
                true,
                false,
                grad_weight,
                in_features,
                rows,
                out_features,
                in_features,
                1.,
                beta,
            )?;
            return act_plain(
                ctx,
                &dy.all(),
                out_features,
                &w.all(),
                in_features,
                true,
                false,
                grad_in,
                in_features,
                rows,
                in_features,
                out_features,
                1.,
                keep,
            )
            .map(|()| false);
        }
        gemm_lhs_transposed(
            ctx,
            grad_out,
            out_features,
            x,
            in_features,
            grad_weight,
            in_features,
            rows,
            out_features,
            in_features,
            1.0f32,
            beta,
        )?;
        gemm_plain(
            ctx,
            grad_out,
            out_features,
            weight,
            in_features,
            grad_in,
            in_features,
            rows,
            in_features,
            out_features,
            1.0f32,
            keep,
        )
        .map(|()| false)
    }

    /// The backward of the chunked recurrence: `(dq, dk, dbeta, dlog_alpha)`,
    /// with `dv` written into `grad_act` at `v_offset` of rows `v_stride` wide.
    /// `grad_o` is read as zero on padding rows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn chunk_backward(
        &self,
        shape: ChunkShape,
        acts: &GatedDeltaActivations,
        act: &CudaSlice<f32>,
        grad_o: &CudaSlice<f32>,
        grad_act: &mut CudaSlice<f32>,
        v_offset: usize,
        v_stride: usize,
        values_only: bool,
    ) -> Result<[CudaSlice<f32>; 4], NetworkError> {
        let _timer =
            crate::gpu_transformer::fp8_profile::section(&self.gpu.context.stream, "gdn_chunk_bwd");
        if (shape.chunk, shape.key_dim, shape.value_dim) == (64, 64, 128) {
            crate::gpu_transformer::fp8_profile::tiles(
                if self.kernels.sm120 && matches!(shape.heads, 10 | 16) {
                    "gdn_chunk_bwd_saved_dd"
                } else {
                    "gdn_chunk_bwd"
                },
                shape.sequences,
                shape.seq_len,
                shape.heads,
                shape.key_dim,
            );
        }
        let (heads, dk, dv, c) = (shape.heads, shape.key_dim, shape.value_dim, shape.chunk);
        let pairs = shape.sequences * heads;
        let rows = shape.sequences * shape.seq_len;
        let chunks = shape.chunks();
        let items = pairs * chunks;
        let grid = items.min(BACKWARD_BLOCKS);
        // D holds dW^'s right side too, so it is the wider of d_v and d_k.
        // The SM120 Spark scan writes dD beside dstate per physical chunk.
        // Remove its per-block copy. Matching the compiled target matters
        // when an older NVRTC is installed on a newer GPU.
        let tile = self.value_tile(shape);
        let saved_dd = tile == 32;
        let per = 3 * c * c + (if saved_dd { 1 } else { 2 }) * c * dv + c * dv.max(dk) + 2 * c * dk;
        let mut scratch = self.gpu.uninit(grid * per)?;
        // The specialized reverse scan also fills dD in each item's scratch slot.
        let reuse = shape.full_scan() && items == grid && self.kernels.chunk_dstate_full.is_some();
        let state_width = if saved_dd { dk + c } else { dk };
        let mut dstate = self.gpu.uninit(items * dv * state_width)?;
        let dims = [heads, dk, dv, shape.seq_len, c, chunks].map(|v| v as i32);
        unsafe {
            let _dstate = crate::gpu_transformer::fp8_profile::section(
                &self.gpu.context.stream,
                "gdn_dstate",
            );
            let mut b = self.gpu.context.stream.launch_builder(
                self.kernels
                    .chunk_dstate_full
                    .as_ref()
                    .filter(|_| reuse)
                    .unwrap_or(&self.kernels.chunk_dstate),
            );
            b.arg(&mut dstate)
                .arg(grad_o)
                .arg(&acts.w)
                .arg(&acts.m)
                .arg(&acts.cum)
                .arg(&acts.q)
                .arg(&acts.k)
                .arg(&acts.valid);
            dims.iter().for_each(|d| {
                b.arg(d);
            });
            let tile_arg = tile as i32;
            b.arg(&tile_arg);
            if reuse {
                b.arg(&mut scratch);
            }
            let shared = (tile * (dk + 1) + c * tile + 2 * c) * 4;
            b.launch(blocks(pairs * dv.div_ceil(tile), shared))
                .map_err(cuda_err("gdn_chunk_dstate"))?;
        }
        let mut gq = self.gpu.uninit(rows * heads * dk)?;
        let mut gk = self.gpu.uninit(rows * heads * dk)?;
        let mut gbeta = self.gpu.uninit(rows * heads)?;
        let mut glog = self.gpu.uninit(rows * heads)?;
        let (ld, off) = (v_stride as i32, v_offset as i32);
        let (vld, voff) = if values_only {
            ((heads * dv) as i32, 0)
        } else {
            (ld, off)
        };
        debug_assert_eq!(act.len(), rows * vld as usize);
        unsafe {
            let mut b = self.gpu.context.stream.launch_builder(
                self.kernels
                    .chunk_backward_full
                    .as_ref()
                    .filter(|_| reuse)
                    .unwrap_or(&self.kernels.chunk_backward),
            );
            b.arg(&mut gq)
                .arg(&mut gk)
                .arg(grad_act)
                .arg(&ld)
                .arg(&off)
                .arg(&mut gbeta)
                .arg(&mut glog)
                .arg(&mut scratch)
                .arg(&dstate)
                .arg(grad_o)
                .arg(&acts.u)
                .arg(&acts.w)
                .arg(&acts.m)
                .arg(&acts.cum)
                .arg(&acts.states)
                .arg(&acts.q)
                .arg(&acts.k)
                .arg(act)
                .arg(&vld)
                .arg(&voff)
                .arg(&acts.beta)
                .arg(&acts.valid);
            dims.iter().for_each(|d| {
                b.arg(d);
            });
            let items_arg = items as i32;
            b.arg(&items_arg);
            b.launch(blocks(grid, 7 * c * 4))
                .map_err(cuda_err("gdn_chunk_backward"))?;
        }
        Ok([gq, gk, gbeta, glog])
    }

    /// Accumulate the SGD projection gradients directly from saved BF16 inputs.
    #[allow(clippy::too_many_arguments)]
    fn direct_projection(
        &self,
        parts: &mut [&mut crate::Linear],
        w: &Act,
        input: &Act,
        grad_out: &cudarc::driver::CudaView<'_, f32>,
        rows: usize,
        grad_in: &mut CudaSlice<f32>,
        keep: f32,
    ) -> Result<(), NetworkError> {
        let cols = parts[0].in_features();
        let units = parts.iter().map(|p| p.out_features()).sum();
        let dy = self.gpu.narrowed(grad_out, rows * units, true)?;

        if parts.len() == 1 {
            self.gpu
                .accumulate_projection_grad(parts[0], &dy.all(), &input.all(), true, rows)?;
        } else {
            self.gpu.accumulate_packed_projection_grad(
                parts,
                &dy.all(),
                &input.all(),
                true,
                rows,
            )?;
        }
        self.gpu.linear_packed_backward_input(
            &w.all(),
            units,
            cols,
            &dy.all(),
            true,
            false,
            grad_in,
            rows,
            keep,
        )
    }

    /// Return the input gradient. Accumulate into model parameters when supplied.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn backward(
        &self,
        layer: &DeviceGatedDelta,
        grads: &mut DeviceGatedDelta,
        mut targets: Option<&mut GatedDeltaNet>,
        acts: &GatedDeltaActivations,
        input: &CudaSlice<f32>,
        grad_output: &CudaSlice<f32>,
        rows: usize,
        layout: Layout<'_>,
    ) -> Result<CudaSlice<f32>, NetworkError> {
        let c = &layer.config;
        let (heads, dk, dv, d) = (c.n_heads, c.key_dim, c.value_dim, layer.d_model);
        let (keys, values) = (heads * dk, heads * dv);
        let width = 2 * keys + values;
        let seq_len = layout.seq_len(rows);
        let shape = ChunkShape {
            sequences: rows / seq_len,
            seq_len,
            chunk: c.chunk.max(1),
            heads,
            key_dim: dk,
            value_dim: dv,
        };

        // out = W_o (norm(o) * sigmoid(W_g2 W_g1 x)), the norm and gate
        // are recomputed here unless the SGD path kept them.
        let output_written;
        let (grad_o, grad_gate_logit) = {
            let computed;
            let (gated, normed, gate, inv_rms) = if let Some(saved) = &acts.saved {
                &saved.gate
            } else {
                let gate_logit =
                    self.project(&layer.gate_up, values, c.gate_rank, &acts.gate_hidden, rows)?;
                computed =
                    self.out_norm_gate(&acts.o, &layer.norm, &gate_logit, rows, heads, dv)?;
                &computed
            };
            let mut grad_gated = self.gpu.uninit(rows * values)?;
            if let (Some(saved), Some(target)) = (&acts.saved, targets.as_deref_mut()) {
                self.direct_projection(
                    &mut [&mut target.output],
                    &layer.projected.as_ref().unwrap()[1],
                    &saved.inputs[1],
                    &grad_output.slice(..),
                    rows,
                    &mut grad_gated,
                    0.,
                )?;
                output_written = true;
            } else {
                let mut output = targets
                    .as_deref_mut()
                    .map(|p| device_of_mut(&mut p.output))
                    .transpose()?;
                output_written = self.project_backward(
                    layer.projected.as_ref().map(|w| &w[1]),
                    &layer.output,
                    &mut grads.output,
                    d,
                    values,
                    gated,
                    grad_output,
                    rows,
                    &mut grad_gated,
                    0.0,
                    output.as_mut_slice(),
                )?;
            }
            self.out_norm_gate_backward(
                &grad_gated,
                &acts.o,
                &layer.norm,
                gate,
                normed,
                inv_rms,
                &mut grads.norm,
                rows,
                heads,
                dv,
            )?
        };
        let mut grad_hidden = self.gpu.uninit(rows * c.gate_rank)?;
        self.project_backward(
            None,
            &layer.gate_up,
            &mut grads.gate_up,
            values,
            c.gate_rank,
            &acts.gate_hidden,
            &grad_gate_logit,
            rows,
            &mut grad_hidden,
            0.0,
            &mut [],
        )?;
        let mut grad_input = self.gpu.uninit(rows * d)?;
        if layer.controls.is_none() {
            self.project_backward(
                None,
                &layer.gate_down,
                &mut grads.gate_down,
                c.gate_rank,
                d,
                input,
                &grad_hidden,
                rows,
                &mut grad_input,
                0.0,
                &mut [],
            )?;
        }
        // Convolution backward already needs its pre-SiLU result again.
        // Recompute it here so the recurrence can consume the accompanying
        // values, instead of saving the entire post-SiLU QKV for every layer.
        let keep = if acts.tail.is_some() {
            c.conv_size - 1
        } else {
            0
        };
        let sequences = shape.sequences;
        let joined_rows = sequences * (keep + seq_len);
        let joined = acts
            .tail
            .as_ref()
            .map(|tail| self.join_tail(tail, &acts.pre, sequences, keep, seq_len, width))
            .transpose()?;
        let pre = joined.as_ref().unwrap_or(&acts.pre);
        // Q and K are already saved. In a straight sequence, retain only
        // the V columns of the replay and use their compact input stride.
        let saved_conv = acts.saved.as_ref().and_then(|v| v.convolution.as_ref());
        let values_only =
            saved_conv.is_none() && c.conv_size != 0 && keep == 0 && acts.sources.is_none();
        let (conv, act) = if saved_conv.is_none() && c.conv_size != 0 {
            let (conv, act) = self.conv_silu_at(
                pre,
                &layer.conv,
                joined_rows,
                width,
                c.conv_size,
                keep + seq_len,
                acts.sources.as_ref(),
                Some(if values_only { 2 * keys } else { 0 }),
            )?;
            let act = if keep == 0 {
                act
            } else {
                self.chunk_of(&act, sequences, keep, seq_len, width)?
            };
            (Some(conv), Some(act))
        } else {
            (None, None)
        };
        let mut grad_act = self.gpu.uninit(rows * width)?;
        let [grad_q, grad_k, grad_beta, grad_log_alpha] = self.chunk_backward(
            shape,
            acts,
            saved_conv.map(|p| &p.1).or(act.as_ref()).unwrap_or(pre),
            &grad_o,
            &mut grad_act,
            2 * keys,
            width,
            values_only,
        )?;
        drop(act);
        let (grad_write, grad_decay) = self.gates_backward(
            &grad_beta,
            &grad_log_alpha,
            &acts.beta,
            &acts.log_alpha,
            &acts.decay_logit,
            &layer.decay_scale,
            &acts.valid,
            &mut grads.decay_bias,
            &mut grads.decay_scale,
            rows,
            heads,
        )?;
        if let Some(w) = &layer.controls {
            let x = self.gpu.narrowed(&input.slice(..), rows * d, true)?;
            self.controls_backward(
                w,
                grads,
                &x,
                [&grad_hidden, &grad_write, &grad_decay],
                &mut grad_input,
                rows,
            )?;
        } else {
            for (weight, grad_weight, grad) in [
                (&layer.write, &mut grads.write, &grad_write),
                (&layer.decay, &mut grads.decay, &grad_decay),
            ] {
                self.project_backward(
                    None,
                    weight,
                    grad_weight,
                    heads,
                    d,
                    input,
                    grad,
                    rows,
                    &mut grad_input,
                    1.0,
                    &mut [],
                )?;
            }
        }
        // L2 norm, SiLU, convolution, projections.
        for (out, norms, grad, offset) in [
            (&acts.q, &acts.q_norms, &grad_q, 0),
            (&acts.k, &acts.k_norms, &grad_k, keys),
        ] {
            self.l2norm_backward(
                &mut grad_act,
                out,
                norms,
                grad,
                rows,
                heads,
                dk,
                width,
                offset,
            )?;
        }
        let grad_pre = if let Some(conv) = saved_conv.map(|p| &p.0).or(conv.as_ref()) {
            // The history rows feed the convolution but take no gradient.
            let upstream = if keep == 0 {
                grad_act
            } else {
                let zero = self.gpu.zeros(sequences * keep * width)?;
                self.join_tail(&zero, &grad_act, sequences, keep, seq_len, width)?
            };
            let grad = self.conv_silu_backward_at(
                &upstream,
                conv,
                pre,
                &layer.conv,
                &mut grads.conv,
                joined_rows,
                width,
                c.conv_size,
                keep + seq_len,
                acts.sources.as_ref(),
            )?;
            if keep == 0 {
                grad
            } else {
                self.chunk_of(&grad, sequences, keep, seq_len, width)?
            }
        } else {
            grad_act
        };
        let qkv_written = if let (Some(saved), Some(p)) = (&acts.saved, targets.as_deref_mut()) {
            self.direct_projection(
                &mut [&mut p.query, &mut p.key, &mut p.value],
                &layer.projected.as_ref().unwrap()[0],
                &saved.inputs[0],
                &grad_pre.slice(..),
                rows,
                &mut grad_input,
                1.,
            )?;
            true
        } else {
            let mut qkv = if let Some(p) = targets.as_deref_mut() {
                Some([
                    device_of_mut(&mut p.query)?,
                    device_of_mut(&mut p.key)?,
                    device_of_mut(&mut p.value)?,
                ])
            } else {
                None
            };
            self.project_backward(
                layer.projected.as_ref().map(|w| &w[0]),
                &layer.qkv,
                &mut grads.qkv,
                width,
                d,
                input,
                &grad_pre,
                rows,
                &mut grad_input,
                1.0,
                qkv.as_mut().map_or(&mut [], |x| &mut x[..]),
            )?
        };
        if let Some(p) = targets {
            grads.accumulate_into(&self.gpu, p, qkv_written, output_written)?;
        }
        Ok(grad_input)
    }

    /// The training forward over `[rows, d_model]`: chunked, padding rows
    /// output zero from the recurrence and leave the state alone.
    pub(crate) fn forward(
        &self,
        layer: &DeviceGatedDelta,
        input: &CudaSlice<f32>,
        rows: usize,
        layout: Layout<'_>,
    ) -> Result<GatedDeltaForward, NetworkError> {
        layout.check(rows)?;
        let flags: Vec<i32> = (0..rows).map(|r| i32::from(layout.is_valid(r))).collect();
        let valid = self.gpu.upload_flags(&flags)?;
        self.forward_flags(layer, input, rows, layout.seq_len(rows), valid)
    }

    /// [`Gdn::forward`] with the padding mask already on the device, one flag
    /// a row, nonzero for a real token.
    pub(crate) fn forward_flags(
        &self,
        layer: &DeviceGatedDelta,
        input: &CudaSlice<f32>,
        rows: usize,
        seq_len: usize,
        valid: CudaSlice<i32>,
    ) -> Result<GatedDeltaForward, NetworkError> {
        self.forward_carried(layer, input, rows, seq_len, valid, None, false)
    }

    /// `[sequences, keep + seq_len, width]`: each sequence's `tail` rows, then
    /// its `chunk` rows.
    fn join_tail(
        &self,
        tail: &CudaSlice<f32>,
        chunk: &CudaSlice<f32>,
        sequences: usize,
        keep: usize,
        seq_len: usize,
        width: usize,
    ) -> Result<CudaSlice<f32>, NetworkError> {
        let joined_len = (keep + seq_len) * width;
        let mut joined = self.gpu.uninit(sequences * joined_len)?;
        let stream = &self.gpu.context.stream;
        for sequence in 0..sequences {
            let at = sequence * joined_len;
            stream
                .memcpy_dtod(
                    &tail.slice(sequence * keep * width..(sequence + 1) * keep * width),
                    &mut joined.slice_mut(at..at + keep * width),
                )
                .map_err(cuda_err("device copy"))?;
            stream
                .memcpy_dtod(
                    &chunk.slice(sequence * seq_len * width..(sequence + 1) * seq_len * width),
                    &mut joined.slice_mut(at + keep * width..at + joined_len),
                )
                .map_err(cuda_err("device copy"))?;
        }
        Ok(joined)
    }

    /// The chunk rows of a [`Gdn::join_tail`] layout.
    fn chunk_of(
        &self,
        joined: &CudaSlice<f32>,
        sequences: usize,
        keep: usize,
        seq_len: usize,
        width: usize,
    ) -> Result<CudaSlice<f32>, NetworkError> {
        let joined_len = (keep + seq_len) * width;
        let mut chunk = self.gpu.uninit(sequences * seq_len * width)?;
        for sequence in 0..sequences {
            let at = sequence * joined_len + keep * width;
            self.gpu
                .context
                .stream
                .memcpy_dtod(
                    &joined.slice(at..at + seq_len * width),
                    &mut chunk
                        .slice_mut(sequence * seq_len * width..(sequence + 1) * seq_len * width),
                )
                .map_err(cuda_err("device copy"))?;
        }
        Ok(chunk)
    }

    /// [`Gdn::forward_flags`] from `carried` states rather than zero, as
    /// `GatedDeltaNet::forward_train_carried` does.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_carried(
        &self,
        layer: &DeviceGatedDelta,
        input: &CudaSlice<f32>,
        rows: usize,
        seq_len: usize,
        valid: CudaSlice<i32>,
        carried: Option<Carried<'_>>,
        holes: bool,
    ) -> Result<GatedDeltaForward, NetworkError> {
        let c = &layer.config;
        let (heads, dk, dv, d) = (c.n_heads, c.key_dim, c.value_dim, layer.d_model);
        let (keys, values) = (heads * dk, heads * dv);
        let width = 2 * keys + values;
        let shape = ChunkShape {
            sequences: rows / seq_len,
            seq_len,
            chunk: c.chunk.max(1),
            heads,
            key_dim: dk,
            value_dim: dv,
        };

        let mut saved_input = None;
        let mut controls = None;
        let pre = if let Some(w) = &layer.controls {
            let x = self.gpu.narrowed(&input.slice(..), rows * d, true)?;
            controls = Some(self.controls(w, &x, rows, d, heads)?);
            self.project_narrow(&layer.projected.as_ref().unwrap()[0], width, d, &x, rows)?
        } else if layer.reuse_intermediates {
            let x = self.gpu.narrowed(&input.slice(..), rows * d, true)?;
            let pre =
                self.project_narrow(&layer.projected.as_ref().unwrap()[0], width, d, &x, rows)?;
            saved_input = Some(x);
            pre
        } else {
            self.project_large(
                &layer.qkv,
                layer.projected.as_ref().map(|w| &w[0]),
                width,
                d,
                input,
                rows,
            )?
        };
        let keep = c.conv_size.saturating_sub(1);
        let tail = match &carried {
            Some(carried) if c.conv_size > 0 => Some(self.gpu.upload(carried.tail)?),
            _ => None,
        };
        // With invalid rows between valid ones, each row's convolution reads
        // only the valid rows before it.
        let sources = if holes && c.conv_size > 0 {
            let joined = if tail.is_some() { keep } else { 0 };
            Some(self.conv_sources(
                &valid,
                shape.sequences,
                joined + seq_len,
                joined,
                c.conv_size,
            )?)
        } else {
            None
        };
        let mut saved_conv = None;
        let act = if c.conv_size == 0 {
            self.gpu
                .context
                .stream
                .clone_dtod(&pre)
                .map_err(cuda_err("device copy"))?
        } else if let Some(tail) = &tail {
            let sequences = shape.sequences;
            let joined = self.join_tail(tail, &pre, sequences, keep, seq_len, width)?;
            let (_, act) = self.conv_silu_at(
                &joined,
                &layer.conv,
                sequences * (keep + seq_len),
                width,
                c.conv_size,
                keep + seq_len,
                sources.as_ref(),
                None,
            )?;
            self.chunk_of(&act, sequences, keep, seq_len, width)?
        } else {
            let (conv, act) = self.conv_silu_at(
                &pre,
                &layer.conv,
                rows,
                width,
                c.conv_size,
                seq_len,
                sources.as_ref(),
                layer.reuse_intermediates.then_some(0),
            )?;
            if layer.reuse_intermediates {
                saved_conv = Some(conv);
            }
            act
        };
        let (q, q_norms) = self.l2norm(&act, rows, heads, dk, width, 0)?;
        let (k, k_norms) = self.l2norm(&act, rows, heads, dk, width, keys)?;
        let (saved_hidden, write_logit, decay_raw) = if let Some([h, w, a]) = controls {
            (Some(h), w, a)
        } else {
            (
                None,
                self.project(&layer.write, heads, d, input, rows)?,
                self.project(&layer.decay, heads, d, input, rows)?,
            )
        };
        let [beta, log_alpha, decay_logit] = self.gates(
            &write_logit,
            &decay_raw,
            &layer.decay_bias,
            &layer.decay_scale,
            &valid,
            rows,
            heads,
        )?;

        let (u, w, m, cum) =
            self.chunk_prepare(shape, &q, &k, &act, 2 * keys, width, &beta, &log_alpha)?;
        let convolution = saved_conv.map(|conv| (conv, act));
        let (o, states) = self.chunk_scan(
            shape,
            &u,
            &w,
            &m,
            &cum,
            &q,
            &k,
            &valid,
            carried.as_ref().map(|carried| carried.heads),
        )?;

        let gate_hidden = match saved_hidden {
            Some(h) => h,
            None => self.project(&layer.gate_down, c.gate_rank, d, input, rows)?,
        };
        let gate_logit = self.project(&layer.gate_up, values, c.gate_rank, &gate_hidden, rows)?;
        let mut saved = None;
        let output = if let Some(x) = saved_input {
            let gate = self.out_norm_gate(&o, &layer.norm, &gate_logit, rows, heads, dv)?;
            let y = self.gpu.narrowed(&gate.0.slice(..), rows * values, true)?;
            let output =
                self.project_narrow(&layer.projected.as_ref().unwrap()[1], d, values, &y, rows)?;
            saved = Some(Box::new(SavedProjections {
                inputs: [x, y],
                gate,
                convolution,
            }));
            output
        } else if let Some(weights) = &layer.projected {
            let gated = self.gated_operand(&o, &layer.norm, &gate_logit, rows, heads, dv)?;
            self.project_narrow(&weights[1], d, values, &gated, rows)?
        } else {
            let (gated, ..) = self.out_norm_gate(&o, &layer.norm, &gate_logit, rows, heads, dv)?;
            self.project(&layer.output, d, values, &gated, rows)?
        };
        Ok((
            output,
            GatedDeltaActivations {
                saved,
                pre,
                q,
                q_norms,
                k,
                k_norms,
                beta,
                log_alpha,
                decay_logit,
                u,
                w,
                m,
                cum,
                states,
                o,
                gate_hidden,
                valid,
                tail,
                sources,
            },
        ))
    }
}

/// One layer's recurrent decode state for `sequences` sequences: the state
/// matrices `[sequences, heads, d_v, d_k]` and the convolution tail, the last
/// `conv_size - 1` pre-convolution rows, `[sequences, conv_size - 1, width]`.
pub(crate) struct DecodeState {
    state: CudaSlice<f32>,
    tail: CudaSlice<f32>,
    /// The layer's weights, copied out of its device parameters on first
    /// use. The decoder borrows the model, so they never go stale; forks
    /// share them.
    weights: Option<Arc<DeviceGatedDelta>>,
}

impl DecodeState {
    pub(crate) fn new(
        gpu: &Gpu<'_>,
        config: &GatedDeltaConfig,
        sequences: usize,
    ) -> Result<Self, NetworkError> {
        let c = config;
        let width = c.n_heads * (2 * c.key_dim + c.value_dim);
        Ok(Self {
            state: gpu.zeros(sequences * c.n_heads * c.value_dim * c.key_dim)?,
            tail: gpu.zeros(sequences * c.conv_size.saturating_sub(1) * width)?,
            weights: None,
        })
    }

    /// Back to the state before any position.
    pub(crate) fn reset(&mut self, gpu: &Gpu<'_>) -> Result<(), NetworkError> {
        let stream = &gpu.context.stream;
        stream
            .memset_zeros(&mut self.state)
            .map_err(cuda_err("device memset"))?;
        stream
            .memset_zeros(&mut self.tail)
            .map_err(cuda_err("device memset"))
    }

    /// An independent copy of the state that shares the weights.
    pub(crate) fn fork(&self) -> Result<Self, NetworkError> {
        let copy = |slice: &CudaSlice<f32>| slice.try_clone().map_err(cuda_err("device copy"));
        Ok(Self {
            state: copy(&self.state)?,
            tail: copy(&self.tail)?,
            weights: self.weights.clone(),
        })
    }
}

impl Gdn<'_> {
    /// Continues every sequence of `state` by `rows` new rows of `input`,
    /// `[rows, d_model]` position-major over `sequences`, one token at a time
    /// as [`GatedDeltaNet::forward_cached`] does. Returns the layer output;
    /// padding rows (`valid` zero) output zero and leave the state alone.
    /// `write_only` stops once the state is written and returns `None`: no
    /// output gate, norm or projection.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode<X: DevicePtr<f32>>(
        &self,
        layer: &GatedDeltaNet,
        input: &X,
        rows: usize,
        sequences: usize,
        valid: &CudaSlice<i32>,
        state: &mut DecodeState,
        write_only: bool,
    ) -> Result<Option<CudaSlice<f32>>, NetworkError> {
        if state.weights.is_none() {
            state.weights = Some(Arc::new(DeviceGatedDelta::from_params(&self.gpu, layer)?));
        }
        let layer = state.weights.as_deref().expect("set above");
        let c = &layer.config;
        let (heads, dk, dv, d) = (c.n_heads, c.key_dim, c.value_dim, layer.d_model);
        let (keys, values) = (heads * dk, heads * dv);
        let width = 2 * keys + values;
        let positions = rows / sequences;
        let stream = &self.gpu.context.stream;

        let pre = self.project(&layer.qkv, width, d, input, rows)?;
        let act = if c.conv_size == 0 {
            pre
        } else {
            let mut act = self.gpu.uninit(rows * width)?;
            let dims = [positions, sequences, width, c.conv_size].map(|v| v as i32);
            unsafe {
                let mut b = stream.launch_builder(&self.kernels.decode_conv);
                b.arg(&mut act)
                    .arg(&mut state.tail)
                    .arg(&pre)
                    .arg(&layer.conv)
                    .arg(valid);
                dims.iter().for_each(|v| {
                    b.arg(v);
                });
                b.launch(cfg(sequences * width))
                    .map_err(cuda_err("gdn_decode_conv"))?;
            }
            act
        };
        let (q, _) = self.l2norm(&act, rows, heads, dk, width, 0)?;
        let (k, _) = self.l2norm(&act, rows, heads, dk, width, keys)?;
        let write_logit = self.project(&layer.write, heads, d, input, rows)?;
        let decay_raw = self.project(&layer.decay, heads, d, input, rows)?;
        let [beta, log_alpha, _] = self.gates(
            &write_logit,
            &decay_raw,
            &layer.decay_bias,
            &layer.decay_scale,
            valid,
            rows,
            heads,
        )?;

        let mut o = self.gpu.uninit(rows * values)?;
        let dims = [positions, sequences, heads, dk, dv, width, 2 * keys].map(|v| v as i32);
        unsafe {
            let mut b = stream.launch_builder(&self.kernels.decode_step);
            b.arg(&mut o)
                .arg(&mut state.state)
                .arg(&q)
                .arg(&k)
                .arg(&act)
                .arg(&beta)
                .arg(&log_alpha)
                .arg(valid);
            dims.iter().for_each(|v| {
                b.arg(v);
            });
            b.launch(LaunchConfig {
                grid_dim: ((sequences * heads) as u32, 1, 1),
                block_dim: ((dv as u32).min(CHUNK_THREADS), 1, 1),
                shared_mem_bytes: 0,
            })
            .map_err(cuda_err("gdn_decode_step"))?;
        }
        if write_only {
            return Ok(None);
        }

        let gate_hidden = self.project(&layer.gate_down, c.gate_rank, d, input, rows)?;
        let gate_logit = self.project(&layer.gate_up, values, c.gate_rank, &gate_hidden, rows)?;
        let (gated, ..) = self.out_norm_gate(&o, &layer.norm, &gate_logit, rows, heads, dv)?;
        self.project(&layer.output, d, values, &gated, rows)
            .map(Some)
    }
}

impl DeviceGatedDelta {
    pub(crate) fn cache_intermediates(&mut self, gpu: &Gpu<'_>) -> Result<(), NetworkError> {
        debug_assert!(gpu.context.mixed_precision && !gpu.context.half_accumulate);
        self.reuse_intermediates = true;
        self.pack_projections(gpu)
    }

    /// The mixed cuBLAS path uses BF16 multiplies already. Store both
    /// operands in that format for the wide training projections and keep
    /// their outputs and accumulators FP32. Never narrow state or gates.
    pub(crate) fn pack_projections(&mut self, gpu: &Gpu<'_>) -> Result<(), NetworkError> {
        if gpu.context.mixed_precision
            && !gpu.context.half_accumulate
            && (self.reuse_intermediates
                || (matches!(self.d_model, 1280 | 2048)
                    && self.config.n_heads * 128 == self.d_model
                    && self.config.key_dim == 64
                    && self.config.value_dim == 128))
        {
            let pack = |src: &CudaSlice<f32>| gpu.narrowed(&src.slice(..), src.len(), true);
            self.projected = Some([pack(&self.qkv)?, pack(&self.output)?]);
            if !self.reuse_intermediates && self.config.gate_rank == 32 && self.config.n_heads <= 16
            {
                let mut joined = gpu.zeros(64 * self.d_model)?;
                let mut offset = 0;
                for src in [&self.gate_down, &self.write, &self.decay] {
                    let end = offset + src.len();
                    gpu.context
                        .stream
                        .memcpy_dtod(src, &mut joined.slice_mut(offset..end))
                        .map_err(cuda_err("GDN control weights"))?;
                    offset = end;
                }
                self.controls = Some(pack(&joined)?);
            }
        }
        Ok(())
    }

    /// Training projections either write all elements with beta=0 or
    /// bypass these two scratch tensors and write to the model directly.
    pub(crate) fn gradient_buffers(
        &self,
        gpu: &Gpu<'_>,
        fresh_projections: bool,
    ) -> Result<Self, NetworkError> {
        let projection = |b: &CudaSlice<f32>| {
            if fresh_projections {
                gpu.uninit(b.len())
            } else {
                gpu.zeros(b.len())
            }
        };
        let zero = |b: &CudaSlice<f32>| gpu.zeros(b.len());
        Ok(Self {
            config: self.config.clone(),
            d_model: self.d_model,
            reuse_intermediates: false,
            projected: None,
            controls: None,
            qkv: projection(&self.qkv)?,
            decay: zero(&self.decay)?,
            write: zero(&self.write)?,
            decay_bias: zero(&self.decay_bias)?,
            decay_scale: zero(&self.decay_scale)?,
            conv: zero(&self.conv)?,
            gate_down: zero(&self.gate_down)?,
            gate_up: zero(&self.gate_up)?,
            norm: zero(&self.norm)?,
            output: projection(&self.output)?,
        })
    }

    /// Copies a host layer's weights to the device. LoRA adapters are not
    /// supported here yet.
    pub(crate) fn upload(gpu: &Gpu<'_>, layer: &GatedDeltaNet) -> Result<Self, NetworkError> {
        let linears = [
            &layer.query,
            &layer.key,
            &layer.value,
            &layer.decay,
            &layer.write,
            &layer.gate_down,
            &layer.gate_up,
            &layer.output,
        ];
        if linears.iter().any(|l| l.lora.is_some()) {
            return Err(NetworkError::UnsupportedCuda(
                "a LoRA adapter on a Gated DeltaNet projection".into(),
            ));
        }
        let weight = |linear: &Linear| gpu.upload(&linear.weight.value.data);
        let qkv = linears[..3]
            .iter()
            .map(|l| l.weight.value.data.as_slice())
            .collect::<Vec<_>>()
            .concat();
        Ok(Self {
            config: layer.config.clone(),
            d_model: layer.d_model(),
            reuse_intermediates: false,
            projected: None,
            controls: None,
            qkv: gpu.upload(&qkv)?,
            decay: weight(&layer.decay)?,
            write: weight(&layer.write)?,
            decay_bias: gpu.upload(&layer.decay_bias.value.data)?,
            decay_scale: gpu.upload(&layer.decay_scale.value.data)?,
            conv: gpu.upload(&layer.conv.value.data)?,
            gate_down: weight(&layer.gate_down)?,
            gate_up: weight(&layer.gate_up)?,
            norm: gpu.upload(&layer.output_norm.weight.value.data)?,
            output: weight(&layer.output)?,
        })
    }
}

impl DeviceGatedDelta {
    /// The layer's weights, copied out of their device parameters: the
    /// training path, where the optimizer moves them between steps.
    pub(crate) fn from_params(gpu: &Gpu<'_>, layer: &GatedDeltaNet) -> Result<Self, NetworkError> {
        let _timer =
            crate::gpu_transformer::fp8_profile::section(&gpu.context.stream, "gdn_weights");
        let linears = [
            &layer.query,
            &layer.key,
            &layer.value,
            &layer.decay,
            &layer.write,
            &layer.gate_down,
            &layer.gate_up,
            &layer.output,
        ];
        if linears.iter().any(|l| l.lora.is_some()) {
            return Err(NetworkError::UnsupportedCuda(
                "a LoRA adapter on a Gated DeltaNet projection".into(),
            ));
        }
        let stream = &gpu.context.stream;
        let copy = |param: &Param| -> Result<CudaSlice<f32>, NetworkError> {
            let device = param.device.as_ref().ok_or_else(|| {
                NetworkError::Cuda("a Gated DeltaNet weight is not resident on the device".into())
            })?;
            stream
                .clone_dtod(device.value())
                .map_err(cuda_err("device copy"))
        };
        let parts = [&layer.query, &layer.key, &layer.value].map(|l| &l.weight);
        let mut qkv = gpu.uninit(parts.iter().map(|p| p.value.data.len()).sum())?;
        let mut base = 0;
        for part in parts {
            let len = part.value.data.len();
            let source = part
                .device
                .as_ref()
                .ok_or_else(|| {
                    NetworkError::Cuda(
                        "a Gated DeltaNet weight is not resident on the device".into(),
                    )
                })?
                .value();
            stream
                .memcpy_dtod(source, &mut qkv.slice_mut(base..base + len))
                .map_err(cuda_err("device copy"))?;
            base += len;
        }
        Ok(Self {
            config: layer.config.clone(),
            d_model: layer.d_model(),
            reuse_intermediates: false,
            projected: None,
            controls: None,
            qkv,
            decay: copy(&layer.decay.weight)?,
            write: copy(&layer.write.weight)?,
            decay_bias: copy(&layer.decay_bias)?,
            decay_scale: copy(&layer.decay_scale)?,
            conv: copy(&layer.conv)?,
            gate_down: copy(&layer.gate_down.weight)?,
            gate_up: copy(&layer.gate_up.weight)?,
            norm: copy(&layer.output_norm.weight)?,
            output: copy(&layer.output.weight)?,
        })
    }

    /// Adds these gradients (`dL/dw`, as [`Gdn::backward`] writes them) into
    /// the layer's device parameters, which hold `-dL/dw`.
    pub(crate) fn accumulate_into(
        &self,
        gpu: &Gpu<'_>,
        layer: &mut GatedDeltaNet,
        qkv_written: bool,
        output_written: bool,
    ) -> Result<(), NetworkError> {
        let _timer =
            crate::gpu_transformer::fp8_profile::section(&gpu.context.stream, "gdn_grad_add");
        // A view pins the packed gradient until its add is enqueued.
        // All reads and writes are ordered on the model stream.
        if !qkv_written {
            let q = layer.query.weight.value.data.len();
            let k = layer.key.weight.value.data.len();
            add_negated(gpu, &mut layer.query.weight, self.qkv.slice(..q))?;
            add_negated(gpu, &mut layer.key.weight, self.qkv.slice(q..q + k))?;
            add_negated(gpu, &mut layer.value.weight, self.qkv.slice(q + k..))?;
        }
        if !output_written {
            add_negated(gpu, &mut layer.output.weight, self.output.slice(..))?;
        }
        for (param, grad) in [
            (&mut layer.decay.weight, &self.decay),
            (&mut layer.write.weight, &self.write),
            (&mut layer.decay_bias, &self.decay_bias),
            (&mut layer.decay_scale, &self.decay_scale),
            (&mut layer.conv, &self.conv),
            (&mut layer.gate_down.weight, &self.gate_down),
            (&mut layer.gate_up.weight, &self.gate_up),
            (&mut layer.output_norm.weight, &self.norm),
        ] {
            add_negated(gpu, param, grad.slice(..))?;
        }
        Ok(())
    }
}

/// `negated_grad -= grad`, overwriting a gradient left from the last step.
fn add_negated(
    gpu: &Gpu<'_>,
    param: &mut Param,
    grad: cudarc::driver::CudaView<'_, f32>,
) -> Result<(), NetworkError> {
    let device = param.device.as_mut().ok_or_else(|| {
        NetworkError::Cuda("a Gated DeltaNet weight is not resident on the device".into())
    })?;
    if device.is_frozen() {
        return Ok(());
    }
    let beta = device.grad_beta();
    gpu.axpby_view(device.negated_grad_mut(), &grad, grad.len(), -1.0, beta)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_training::cuda_doctor;
    use crate::ffn::{silu, silu_derivative};
    use crate::gated_delta::{block, chunk_forward, sigmoid, softplus};
    use crate::gated_delta_math::tests::values;
    use crate::gated_delta_math::{
        depthwise_causal_conv, depthwise_causal_conv_backward, l2_normalize_heads,
        l2_normalize_heads_backward,
    };
    use crate::gpu_transformer::GpuContext;
    use crate::matrix::Matrix;
    use crate::norm::RmsNorm;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn cuda_or_skip() -> Option<Arc<GpuContext>> {
        match cuda_doctor(0, 8192) {
            Ok(_) => Some(GpuContext::new(0).expect("the CUDA doctor passed")),
            Err(NetworkError::Cuda(message))
                if message.contains("NO_DEVICE") || message.contains("no CUDA-capable device") =>
            {
                crate::cuda_training::skip_without_cuda();
                None
            }
            Err(error) => panic!("CUDA is present but the CUDA doctor failed: {error}"),
        }
    }

    fn assert_close(label: &str, device: &[f32], host: &[f32], tolerance: f32) {
        assert_eq!(device.len(), host.len(), "{label}: length");
        for (index, (a, b)) in device.iter().zip(host).enumerate() {
            assert!(
                (a - b).abs() <= tolerance,
                "{label}[{index}]: {a} on the device vs {b} on the host"
            );
        }
    }

    /// `|a - b| <= tolerance * max(1, |b|)`: weight gradients sum over every
    /// row, so their size grows with the batch.
    fn assert_relative(label: &str, device: &[f32], host: &[f32], tolerance: f32) {
        let scaled: Vec<f32> = device
            .iter()
            .zip(host)
            .map(|(a, b)| b + (a - b) / b.abs().max(1.0))
            .collect();
        assert_close(label, &scaled, host, tolerance);
    }

    fn matrix(rows: usize, cols: usize, seed: u32) -> Matrix {
        Matrix::from_vec(rows, cols, values(rows * cols, seed))
    }

    #[test]
    fn gdn_conv_silu_matches_cpu_or_skips_without_device() {
        check_conv_silu(10, 6, 3, 5);
    }

    #[test]
    fn gdn_conv_four_taps_crosses_stripes_and_sequence_boundaries() {
        check_conv_silu(259, 64, 4, 37);
        check_conv_silu(267, 32, 4, 3);
    }

    fn check_conv_silu(rows: usize, ch: usize, ntaps: usize, seq_len: usize) {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        let gdn = Gdn::new(&context).unwrap();
        let (pre, taps) = (matrix(rows, ch, 1), matrix(ch, ntaps, 2));
        let (dpre, dtaps) = (
            gdn.gpu.upload(&pre.data).unwrap(),
            gdn.gpu.upload(&taps.data).unwrap(),
        );
        let (conv, act) = gdn
            .conv_silu(&dpre, &dtaps, rows, ch, ntaps, seq_len, Some(0))
            .unwrap();
        let host_conv = depthwise_causal_conv(&pre, &taps, seq_len);
        let host_act: Vec<f32> = host_conv.data.iter().map(|&x| silu(x)).collect();
        assert_close(
            "conv",
            &gdn.gpu.download(&conv).unwrap(),
            &host_conv.data,
            1e-5,
        );
        assert_close("act", &gdn.gpu.download(&act).unwrap(), &host_act, 1e-5);

        let (_, only_act) = gdn
            .conv_silu(&dpre, &dtaps, rows, ch, ntaps, seq_len, None)
            .unwrap();
        assert_eq!(
            gdn.gpu.download(&only_act).unwrap(),
            gdn.gpu.download(&act).unwrap()
        );
        let (replay, values) = gdn
            .conv_silu(&dpre, &dtaps, rows, ch, ntaps, seq_len, Some(ch / 2))
            .unwrap();
        assert_eq!(
            gdn.gpu.download(&replay).unwrap(),
            gdn.gpu.download(&conv).unwrap()
        );
        let expected = gdn
            .gpu
            .download(&act)
            .unwrap()
            .chunks_exact(ch)
            .flat_map(|x| x[ch / 2..].iter().copied())
            .collect::<Vec<_>>();
        assert_eq!(gdn.gpu.download(&values).unwrap(), expected);

        let grad_act = matrix(rows, ch, 3);
        let mut grad_conv = grad_act.clone();
        for (g, &x) in grad_conv.data.iter_mut().zip(&host_conv.data) {
            *g *= silu_derivative(x);
        }
        let (host_pre, host_taps) =
            depthwise_causal_conv_backward(&pre, &taps, &grad_conv, seq_len);
        // The taps gradient accumulates into what is there.
        let mut grad_taps = gdn.gpu.upload(&vec![0.5; ch * ntaps]).unwrap();
        let grad_pre = gdn
            .conv_silu_backward(
                &gdn.gpu.upload(&grad_act.data).unwrap(),
                &conv,
                &dpre,
                &dtaps,
                &mut grad_taps,
                rows,
                ch,
                ntaps,
                seq_len,
            )
            .unwrap();
        let shifted: Vec<f32> = host_taps.data.iter().map(|g| g + 0.5).collect();
        assert_close(
            "grad_pre",
            &gdn.gpu.download(&grad_pre).unwrap(),
            &host_pre.data,
            1e-5,
        );
        let actual = gdn.gpu.download(&grad_taps).unwrap();
        if ntaps == 4 && rows >= 256 {
            // The serial FP32 host sum itself rounds by more than 1e-5
            // on long sequences. Check every tap against an independent
            // double-precision dot product with the same absolute tolerance.
            let mut taps64 = vec![0.5f64; ch * ntaps];
            for t in 0..rows {
                for j in 0..ntaps.min(seq_len - t % seq_len) {
                    for c in 0..ch {
                        taps64[c * ntaps + j] += f64::from(pre.data[t * ch + c])
                            * f64::from(grad_conv.data[(t + j) * ch + c]);
                    }
                }
            }
            let reference: Vec<_> = taps64.into_iter().map(|x| x as f32).collect();
            assert_close("grad_taps", &actual, &reference, 1e-5);
            assert_relative("grad_taps vs serial", &actual, &shifted, 1e-5);
        } else {
            assert_close("grad_taps", &actual, &shifted, 1e-5);
        }
    }

    #[test]
    fn gdn_l2norm_matches_cpu_or_skips_without_device() {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        let gdn = Gdn::new(&context).unwrap();
        // Two heads of 3 at column 2 of rows 10 wide; one head is all zeros,
        // so the floor is taken.
        let (rows, heads, dim, stride, offset) = (4, 2, 3, 10, 2);
        let mut input = matrix(rows, stride, 4);
        input.data[stride + offset..stride + offset + dim].fill(0.0);
        let columns = block(&input, 0, rows, offset, heads * dim);
        let (host_out, host_norms) = l2_normalize_heads(&columns, dim);
        let device = gdn.gpu.upload(&input.data).unwrap();
        let (out, norms) = gdn
            .l2norm(&device, rows, heads, dim, stride, offset)
            .unwrap();
        assert_close(
            "out",
            &gdn.gpu.download(&out).unwrap(),
            &host_out.data,
            1e-6,
        );
        assert_close(
            "norms",
            &gdn.gpu.download(&norms).unwrap(),
            &host_norms,
            1e-6,
        );

        let grad_out = matrix(rows, heads * dim, 5);
        let host_grad = l2_normalize_heads_backward(&host_out, &host_norms, &grad_out, dim);
        let mut grad_in = gdn.gpu.upload(&vec![7.0; rows * stride]).unwrap();
        gdn.l2norm_backward(
            &mut grad_in,
            &out,
            &norms,
            &gdn.gpu.upload(&grad_out.data).unwrap(),
            rows,
            heads,
            dim,
            stride,
            offset,
        )
        .unwrap();
        let grad_in = Matrix::from_vec(rows, stride, gdn.gpu.download(&grad_in).unwrap());
        // Large tolerance only for the 1e6-scaled floor head.
        assert_close(
            "grad_in",
            &block(&grad_in, 0, rows, offset, heads * dim).data,
            &host_grad.data,
            1e-3,
        );
        assert!(
            grad_in.row(0)[..offset].iter().all(|&g| g == 7.0),
            "other columns kept"
        );
    }

    #[test]
    fn gdn_gates_matches_cpu_or_skips_without_device() {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        let gdn = Gdn::new(&context).unwrap();
        let (rows, heads) = (6, 3);
        let write_logit = values(rows * heads, 6);
        let decay_raw: Vec<f32> = values(rows * heads, 7).iter().map(|v| v * 30.0).collect();
        let (bias, scale) = (values(heads, 8), values(heads, 9));
        let valid = [1, 1, 0, 1, 1, 0];
        let up = |v: &[f32]| gdn.gpu.upload(v).unwrap();
        let dvalid = gdn.gpu.upload_flags(&valid).unwrap();
        let [beta, log_alpha, decay_logit] = gdn
            .gates(
                &up(&write_logit),
                &up(&decay_raw),
                &up(&bias),
                &up(&scale),
                &dvalid,
                rows,
                heads,
            )
            .unwrap();
        let mut host = [
            vec![0.0; rows * heads],
            vec![0.0; rows * heads],
            vec![0.0; rows * heads],
        ];
        for i in 0..rows * heads {
            let (row, h) = (i / heads, i % heads);
            let z = decay_raw[i] + bias[h];
            host[2][i] = z;
            if valid[row] == 1 {
                host[0][i] = sigmoid(write_logit[i]);
                host[1][i] = -scale[h].exp() * softplus(z);
            }
        }
        assert_close("beta", &gdn.gpu.download(&beta).unwrap(), &host[0], 1e-6);
        assert_close(
            "log_alpha",
            &gdn.gpu.download(&log_alpha).unwrap(),
            &host[1],
            1e-4,
        );
        assert_close(
            "decay_logit",
            &gdn.gpu.download(&decay_logit).unwrap(),
            &host[2],
            1e-6,
        );

        let (grad_beta, grad_log_alpha) = (values(rows * heads, 10), values(rows * heads, 11));
        let mut grad_bias = up(&[1.0; 3]);
        let mut grad_scale = up(&[2.0; 3]);
        let (grad_write, grad_decay) = gdn
            .gates_backward(
                &up(&grad_beta),
                &up(&grad_log_alpha),
                &beta,
                &log_alpha,
                &decay_logit,
                &up(&scale),
                &dvalid,
                &mut grad_bias,
                &mut grad_scale,
                rows,
                heads,
            )
            .unwrap();
        let mut want = [vec![0.0; rows * heads], vec![0.0; rows * heads]];
        let (mut want_bias, mut want_scale) = (vec![1.0f32; heads], vec![2.0f32; heads]);
        for i in 0..rows * heads {
            let (row, h) = (i / heads, i % heads);
            if valid[row] == 0 {
                continue;
            }
            let b = host[0][i];
            want[0][i] = grad_beta[i] * b * (1.0 - b);
            want_scale[h] += grad_log_alpha[i] * host[1][i];
            want[1][i] = grad_log_alpha[i] * -scale[h].exp() * sigmoid(host[2][i]);
            want_bias[h] += want[1][i];
        }
        assert_close(
            "grad_write",
            &gdn.gpu.download(&grad_write).unwrap(),
            &want[0],
            1e-6,
        );
        assert_close(
            "grad_decay",
            &gdn.gpu.download(&grad_decay).unwrap(),
            &want[1],
            1e-5,
        );
        assert_close(
            "grad_bias",
            &gdn.gpu.download(&grad_bias).unwrap(),
            &want_bias,
            1e-5,
        );
        assert_close(
            "grad_scale",
            &gdn.gpu.download(&grad_scale).unwrap(),
            &want_scale,
            1e-4,
        );
    }

    #[test]
    fn gdn_packed_gate_matches_separate_bf16_cast() {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        let gdn = Gdn::new(&context).unwrap();
        let gpu = &gdn.gpu;
        for (rows, heads, dim) in [(5, 2, 7), (137, 10, 128)] {
            let n = rows * heads * dim;
            let o = gpu.upload(&values(n, 12)).unwrap();
            let logit = gpu.upload(&values(n, 13)).unwrap();
            let norm = gpu.upload(&values(dim, 14)).unwrap();
            let (gated, ..) = gdn
                .out_norm_gate(&o, &norm, &logit, rows, heads, dim)
                .unwrap();
            let reference = gpu.narrowed(&gated.slice(..), n, true).unwrap();
            let actual = gdn
                .gated_operand(&o, &norm, &logit, rows, heads, dim)
                .unwrap();
            let bytes = |a: &Act| context.stream.clone_dtoh(&a.all()).unwrap();
            assert!(bytes(&reference) == bytes(&actual));
        }
    }

    #[test]
    fn gdn_out_norm_gate_matches_cpu_or_skips_without_device() {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        let gdn = Gdn::new(&context).unwrap();
        let (rows, heads, dim) = (5, 2, 7);
        let o = matrix(rows, heads * dim, 12);
        let gate_logit = matrix(rows, heads * dim, 13);
        let mut norm = RmsNorm::new(dim, NORM_EPS);
        norm.weight.value.data = values(dim, 14).iter().map(|v| 1.0 + v).collect();
        let per_head = |m: &Matrix| Matrix::from_vec(rows * heads, dim, m.data.clone());
        let host_normed = norm.forward(&per_head(&o)).data;
        let host_gate: Vec<f32> = gate_logit.data.iter().map(|&x| sigmoid(x)).collect();
        let host_gated: Vec<f32> = host_normed
            .iter()
            .zip(&host_gate)
            .map(|(n, g)| n * g)
            .collect();
        let up = |v: &[f32]| gdn.gpu.upload(v).unwrap();
        let (do_, dweight) = (up(&o.data), up(&norm.weight.value.data));
        let (gated, normed, gate, inv_rms) = gdn
            .out_norm_gate(&do_, &dweight, &up(&gate_logit.data), rows, heads, dim)
            .unwrap();
        assert_close(
            "normed",
            &gdn.gpu.download(&normed).unwrap(),
            &host_normed,
            1e-5,
        );
        assert_close("gate", &gdn.gpu.download(&gate).unwrap(), &host_gate, 1e-6);
        assert_close(
            "gated",
            &gdn.gpu.download(&gated).unwrap(),
            &host_gated,
            1e-5,
        );

        let grad_gated = matrix(rows, heads * dim, 15);
        let grad_normed: Vec<f32> = grad_gated
            .data
            .iter()
            .zip(&host_gate)
            .map(|(g, s)| g * s)
            .collect();
        let host_grad_gate: Vec<f32> = (0..grad_gated.data.len())
            .map(|i| grad_gated.data[i] * host_normed[i] * host_gate[i] * (1.0 - host_gate[i]))
            .collect();
        let host_grad_o = norm.backward(
            &per_head(&o),
            &Matrix::from_vec(rows * heads, dim, grad_normed),
        );
        let mut grad_weight = up(&vec![0.0; dim]);
        let (grad_o, grad_gate) = gdn
            .out_norm_gate_backward(
                &up(&grad_gated.data),
                &do_,
                &dweight,
                &gate,
                &normed,
                &inv_rms,
                &mut grad_weight,
                rows,
                heads,
                dim,
            )
            .unwrap();
        assert_close(
            "grad_o",
            &gdn.gpu.download(&grad_o).unwrap(),
            &host_grad_o.data,
            1e-5,
        );
        assert_close(
            "grad_gate",
            &gdn.gpu.download(&grad_gate).unwrap(),
            &host_grad_gate,
            1e-6,
        );
        assert_close(
            "grad_weight",
            &gdn.gpu.download(&grad_weight).unwrap(),
            &norm.weight.grad.data,
            1e-5,
        );
    }

    /// Unit-norm keys and queries, as the layer feeds the recurrence.
    fn unit_heads(rows: usize, heads: usize, dim: usize, seed: u32) -> Matrix {
        l2_normalize_heads(&matrix(rows, heads * dim, seed), dim).0
    }

    #[test]
    fn gdn_chunk_prepare_matches_cpu_or_skips_without_device() {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        let gdn = Gdn::new(&context).unwrap();
        // 37 rows per sequence in chunks of 16: the last chunk has 5 rows. The
        // second sequence ends in 4 padding rows.
        let shape = ChunkShape {
            sequences: 2,
            seq_len: 37,
            chunk: 16,
            heads: 2,
            key_dim: 4,
            value_dim: 5,
        };
        let (heads, dk, dv, c) = (shape.heads, shape.key_dim, shape.value_dim, shape.chunk);
        let rows = shape.sequences * shape.seq_len;
        let valid: Vec<bool> = (0..rows).map(|r| r < rows - 4).collect();
        let q = unit_heads(rows, heads, dk, 16);
        let k = unit_heads(rows, heads, dk, 17);
        let v = matrix(rows, heads * dv, 18);
        let mut beta: Vec<f32> = values(rows * heads, 19)
            .iter()
            .map(|x| 0.5 + 0.5 * x)
            .collect();
        let mut log_alpha: Vec<f32> = values(rows * heads, 20)
            .iter()
            .map(|x| -0.3 + 0.25 * x)
            .collect();
        for row in (0..rows).filter(|&r| !valid[r]) {
            for h in 0..heads {
                beta[row * heads + h] = 0.0;
                log_alpha[row * heads + h] = 0.0;
            }
        }
        let up = |v: &[f32]| gdn.gpu.upload(v).unwrap();
        let (u, w, m, _) = gdn
            .chunk_prepare(
                shape,
                &up(&q.data),
                &up(&k.data),
                &up(&v.data),
                0,
                heads * dv,
                &up(&beta),
                &up(&log_alpha),
            )
            .unwrap();
        let (u, w, m) = (
            gdn.gpu.download(&u).unwrap(),
            gdn.gpu.download(&w).unwrap(),
            gdn.gpu.download(&m).unwrap(),
        );
        let chunks = shape.chunks();
        let state = Matrix::new(dv, dk);
        for seq in 0..shape.sequences {
            for h in 0..heads {
                for chunk in 0..chunks {
                    let row = seq * shape.seq_len + chunk * c;
                    let count = c.min(shape.seq_len - chunk * c);
                    let gate = |g: &[f32]| {
                        (row..row + count)
                            .map(|r| g[r * heads + h])
                            .collect::<Vec<_>>()
                    };
                    let host = chunk_forward(
                        &block(&q, row, count, h * dk, dk),
                        &block(&k, row, count, h * dk, dk),
                        &block(&v, row, count, h * dv, dv),
                        &gate(&beta),
                        &gate(&log_alpha),
                        &state,
                    );
                    let b = (seq * heads + h) * chunks + chunk;
                    let tile = |all: &[f32], width: usize| {
                        let mut out = vec![0.0; c * width];
                        out.copy_from_slice(&all[b * c * width..(b + 1) * c * width]);
                        // Past the chunk's rows the tile must be zero.
                        assert!(out[count * width..].iter().all(|&x| x == 0.0));
                        out.truncate(count * width);
                        out
                    };
                    let label = format!("sequence {seq} head {h} chunk {chunk}");
                    assert_close(&format!("U {label}"), &tile(&u, dv), &host.u.data, 1e-4);
                    assert_close(&format!("W {label}"), &tile(&w, dk), &host.w.data, 1e-4);
                    let m_tile = tile(&m, c);
                    let m_host: Vec<f32> = (0..count)
                        .flat_map(|t| (0..c).map(move |i| (t, i)))
                        .map(|(t, i)| {
                            if i < count {
                                host.m.data[t * count + i]
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    assert_close(&format!("M {label}"), &m_tile, &m_host, 1e-4);
                }
            }
        }
    }

    #[test]
    fn gated_delta_forward_matches_cpu_or_skips_without_device() {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        let gdn = Gdn::new(&context).unwrap();
        let config = GatedDeltaConfig {
            n_heads: 2,
            key_dim: 8,
            value_dim: 12,
            conv_size: 4,
            gate_rank: 4,
            chunk: 64,
        };
        let d_model = 16;
        let mut layer = GatedDeltaNet::new(&config, d_model, &mut StdRng::seed_from_u64(5));
        // Stronger decay and write gates than the initialization, so every
        // part of the recurrence moves the output.
        layer.decay_bias.value.data = vec![0.5, -1.0];
        let (seq_len, rows) = (150, 300);
        let valid: Vec<bool> = (0..rows).map(|r| r < rows - 20).collect();
        let layout = Layout {
            seq_len: Some(seq_len),
            valid: Some(&valid),
        };
        let input = matrix(rows, d_model, 21);
        let (host, _) = layer.forward_train(&input, layout).unwrap();
        let device = DeviceGatedDelta::upload(&gdn.gpu, &layer).unwrap();
        let (out, _) = gdn
            .forward(&device, &gdn.gpu.upload(&input.data).unwrap(), rows, layout)
            .unwrap();
        assert_close("output", &gdn.gpu.download(&out).unwrap(), &host.data, 1e-4);
    }

    #[test]
    fn packed_projection_gradients_match_wide_or_skip_without_device() {
        let Some(_) = cuda_or_skip() else { return };
        let context = GpuContext::with_precision(0, true).unwrap();
        let gdn = Gdn::new(&context).unwrap();
        let gpu = &gdn.gpu;
        let config = GatedDeltaConfig {
            n_heads: 4,
            key_dim: 64,
            value_dim: 128,
            chunk: 64,
            gate_rank: 32,
            conv_size: 4,
        };
        let (rows, d) = (256, 512);
        let mut layer = GatedDeltaNet::new(&config, d, &mut StdRng::seed_from_u64(7));
        for p in layer.params_mut() {
            p.device = Some(Box::new(
                crate::gpu_transformer::DeviceParam::new(context.clone(), &p.value, false).unwrap(),
            ));
        }
        let x = gpu.upload(&matrix(rows, d, 34).data).unwrap();
        let dy = gpu.upload(&matrix(rows, d, 35).data).unwrap();
        let layout = Layout {
            seq_len: Some(128),
            valid: None,
        };
        let mut run = |packed| {
            let mut weights = DeviceGatedDelta::from_params(gpu, &layer).unwrap();
            if packed {
                weights.cache_intermediates(gpu).unwrap();
            }
            let (output, acts) = gdn.forward(&weights, &x, rows, layout).unwrap();
            let mut results = vec![gpu.download(&output).unwrap()];
            for p in layer.params_mut() {
                p.zero_grad();
            }
            for _ in 0..2 {
                let mut grads = weights.gradient_buffers(gpu, packed).unwrap();
                let dx = gdn
                    .backward(
                        &weights,
                        &mut grads,
                        packed.then_some(&mut layer),
                        &acts,
                        &x,
                        &dy,
                        rows,
                        layout,
                    )
                    .unwrap();
                if !packed {
                    grads
                        .accumulate_into(gpu, &mut layer, false, false)
                        .unwrap();
                }
                results.push(gpu.download(&dx).unwrap());
            }
            for w in [&layer.query, &layer.key, &layer.value, &layer.output] {
                let mut grad = Matrix::new(w.out_features(), w.in_features());
                w.weight
                    .device
                    .as_ref()
                    .unwrap()
                    .download_grad(&mut grad)
                    .unwrap();
                results.push(grad.data);
            }
            results
        };
        let reference = run(false);
        for (i, (a, b)) in run(true).iter().zip(reference).enumerate() {
            let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
            let delta: Vec<_> = a.iter().zip(&b).map(|(x, y)| x - y).collect();
            let error = norm(&delta) / norm(&b);
            assert!(
                error < 0.02,
                "packed GDN output or gradient {i}: relative error {error}"
            );
        }
    }

    #[test]
    fn gdn_control_bands_and_accumulation_match_exact_products() {
        let Some(_) = cuda_or_skip() else { return };
        let context = GpuContext::with_precision(0, true).unwrap();
        let gdn = Gdn::new(&context).unwrap();
        let gpu = &gdn.gpu;
        let rows = 17;
        // Exact BF16 values with distinct signs at each band boundary.
        // Include the padded ten-head layout and the completely full tile.
        let sign = |i: usize| if i % 5 < 2 { -1f32 } else { 1f32 };
        for heads in [10, 16] {
            let d = heads * 128;
            let config = GatedDeltaConfig {
                n_heads: heads,
                key_dim: 64,
                value_dim: 128,
                chunk: 64,
                gate_rank: 32,
                conv_size: 4,
            };
            let mut layer = GatedDeltaNet::new(&config, d, &mut StdRng::seed_from_u64(7));
            let mut offset = 0;
            for l in [&mut layer.gate_down, &mut layer.write, &mut layer.decay] {
                for (i, v) in l.weight.value.data.iter_mut().enumerate() {
                    *v = sign(offset + i / d) * sign(i % d) * 0.125;
                }
                offset += l.out_features();
            }
            let mut device = DeviceGatedDelta::upload(gpu, &layer).unwrap();
            device.pack_projections(gpu).unwrap();
            let weights = device.controls.as_ref().unwrap();
            let input = gpu
                .upload(
                    &(0..rows * d)
                        .map(|i| sign(i / d) * sign(i % d) * 0.25)
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            let x = gpu.narrowed(&input.slice(..), rows * d, true).unwrap();
            let mut bands = gdn.controls(weights, &x, rows, d, heads).unwrap();
            let mut start = 0;
            for (b, width) in bands.iter_mut().zip([32, heads, heads]) {
                let mut values = gpu.download(b).unwrap();
                for (i, v) in values.iter_mut().enumerate() {
                    let polarity = sign(i / width) * sign(start + i % width);
                    assert_eq!(*v, polarity * d as f32 / 32.);
                    *v = polarity * 0.5;
                }
                *b = gpu.upload(&values).unwrap();
                start += width;
            }
            let mut dx = gpu.uninit(rows * d).unwrap();
            let mut grads = device.gradient_buffers(gpu, false).unwrap();
            for rep in [1., 2.] {
                gdn.controls_backward(
                    weights,
                    &mut grads,
                    &x,
                    [&bands[0], &bands[1], &bands[2]],
                    &mut dx,
                    rows,
                )
                .unwrap();
                for (i, v) in gpu.download(&dx).unwrap().into_iter().enumerate() {
                    assert_eq!(v, sign(i / d) * sign(i % d) * start as f32 / 16.);
                }
                let mut base = 0;
                for g in [&grads.gate_down, &grads.write, &grads.decay] {
                    for (i, v) in gpu.download(g).unwrap().into_iter().enumerate() {
                        assert_eq!(v, rep * sign(base + i / d) * sign(i % d) * rows as f32 / 8.);
                    }
                    base += g.len() / d;
                }
            }
        }
    }

    #[test]
    fn packed_projection_and_accumulated_gradients_match_exact_products() {
        let Some(_) = cuda_or_skip() else { return };
        let context = GpuContext::with_precision(0, true).unwrap();
        let gdn = Gdn::new(&context).unwrap();
        let gpu = &gdn.gpu;
        // Exact binary fractions. No tolerance for a layout error, lost
        // gradient or a mistaken beta on the two different projections.
        let (rows, d) = (17, 1280);
        let sign = |i: usize| if i.is_multiple_of(3) { 1.0_f32 } else { -1.0 };
        let x = gpu
            .upload(
                &(0..rows * d)
                    .map(|i| sign(i / d) * sign(i % d) * 0.25)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        for (n, keep) in [(2 * d, 1.0), (d, 0.0)] {
            let w = gpu
                .upload(
                    &(0..n * d)
                        .map(|i| sign(i / d) * sign(i % d) * 0.125)
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            let packed = gpu.narrowed(&w.slice(..), w.len(), true).unwrap();
            let y = gdn
                .project_large(&w, Some(&packed), n, d, &x, rows)
                .unwrap();
            for (i, v) in gpu.download(&y).unwrap().into_iter().enumerate() {
                assert_eq!(v, sign(i / n) * sign(i % n) * (d as f32 / 32.0));
            }
            let dy = gpu
                .upload(
                    &(0..rows * n)
                        .map(|i| sign(i / n) * sign(i % n) * 0.5)
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            let mut dw = gpu.upload(&vec![1.0; n * d]).unwrap();
            let mut dx = gpu.upload(&vec![2.0; rows * d]).unwrap();
            gdn.project_backward(
                Some(&packed),
                &w,
                &mut dw,
                n,
                d,
                &x,
                &dy,
                rows,
                &mut dx,
                keep,
                &mut [],
            )
            .unwrap();
            for (i, v) in gpu.download(&dw).unwrap().into_iter().enumerate() {
                assert_eq!(v, 1.0 + sign(i / d) * sign(i % d) * (rows as f32 / 8.0));
            }
            for (i, v) in gpu.download(&dx).unwrap().into_iter().enumerate() {
                assert_eq!(
                    v,
                    2.0 * keep + sign(i / d) * sign(i % d) * (n as f32 / 16.0)
                );
            }
        }
    }

    // 240 full chunks exceed the 224 scratch slots. Compare every row of
    // all five recurrence derivatives before the weight-gradient reductions.
    #[test]
    fn strided_chunk_backward_matches_host_or_skips_without_device() {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        check_strided_chunk(&context);
    }

    #[test]
    fn mixed_strided_chunk_backward_matches_host_or_skips_without_device() {
        let Some(_) = cuda_or_skip() else { return };
        check_strided_chunk(&GpuContext::with_precision(0, true).unwrap());
    }

    fn check_strided_chunk(context: &Arc<GpuContext>) {
        let gdn = Gdn::new(context).unwrap();
        let gpu = &gdn.gpu;
        let (heads, dk, dv, c, seq_len) = (10, 64, 128, 64, 769);
        let shape = ChunkShape {
            sequences: 2,
            heads,
            key_dim: dk,
            value_dim: dv,
            chunk: c,
            seq_len,
        };
        assert!(shape.sequences * heads * (seq_len / c) > BACKWARD_BLOCKS);
        let cfg = GatedDeltaConfig {
            n_heads: heads,
            key_dim: dk,
            value_dim: dv,
            conv_size: 4,
            gate_rank: 4,
            chunk: c,
        };
        let mut layer = GatedDeltaNet::new(&cfg, 16, &mut StdRng::seed_from_u64(6));
        layer.decay_bias.value.data = [0.5, -1.0].repeat(heads / 2);
        let rows = seq_len * shape.sequences;
        let valid: Vec<bool> = (0..rows).map(|r| r < rows - 20).collect();
        let layout = Layout {
            seq_len: Some(seq_len),
            valid: Some(&valid),
        };
        let device = DeviceGatedDelta::upload(gpu, &layer).unwrap();
        let input = gpu.upload(&matrix(rows, 16, 22).data).unwrap();
        let (_, acts) = gdn.forward(&device, &input, rows, layout).unwrap();
        let keys = heads * dk;
        let values = heads * dv;
        let width = 2 * keys + values;
        let (_, v) = gdn
            .conv_silu(
                &acts.pre,
                &device.conv,
                rows,
                width,
                4,
                seq_len,
                Some(2 * keys),
            )
            .unwrap();
        let mut go = matrix(rows, values, 23);
        let mut grad_act = gpu.zeros(rows * width).unwrap();
        let [dq, dk_out, db, dl] = gdn
            .chunk_backward(
                shape,
                &acts,
                &v,
                &gpu.upload(&go.data).unwrap(),
                &mut grad_act,
                2 * keys,
                width,
                true,
            )
            .unwrap();
        go.data[(rows - 20) * values..].fill(0.);
        let read =
            |b: &CudaSlice<f32>| Matrix::from_vec(rows, b.len() / rows, gpu.download(b).unwrap());
        let (q, k, v, beta, log) = (
            read(&acts.q),
            read(&acts.k),
            read(&v),
            read(&acts.beta),
            read(&acts.log_alpha),
        );
        let (dq, dk_out, dv_out, db, dl) = (
            read(&dq),
            read(&dk_out),
            read(&grad_act),
            read(&db),
            read(&dl),
        );
        for seq in 0..shape.sequences {
            for h in 0..heads {
                let mut state = Matrix::new(dv, dk);
                let mut chunks = Vec::new();
                for index in 0..shape.chunks() {
                    let row = seq * seq_len + index * c;
                    let count = c.min(seq_len - index * c);
                    let q = block(&q, row, count, h * dk, dk);
                    let k = block(&k, row, count, h * dk, dk);
                    let v = block(&v, row, count, h * dv, dv);
                    let b = block(&beta, row, count, h, 1).data;
                    let l = block(&log, row, count, h, 1).data;
                    let chunk = chunk_forward(&q, &k, &v, &b, &l, &state);
                    let next = chunk.end_state.clone();
                    chunks.push((row, count, q, k, v, b, state, chunk));
                    state = next;
                }
                let mut ds = Matrix::new(dv, dk);
                for (row, count, q, k, v, b, start, chunk) in chunks.into_iter().rev() {
                    let (gq, gk, gv, mut gb, mut gl, prev) = crate::gated_delta::chunk_backward(
                        &chunk,
                        &q,
                        &k,
                        &v,
                        &b,
                        &start,
                        &block(&go, row, count, h * dv, dv),
                        &ds,
                    );
                    ds = prev;
                    for i in 0..count {
                        if !valid[row + i] {
                            gb[i] = 0.;
                            gl[i] = 0.;
                        }
                    }
                    for (name, actual, col, n, expected) in [
                        ("dq", &dq, h * dk, dk, gq.data),
                        ("dk", &dk_out, h * dk, dk, gk.data),
                        ("dv", &dv_out, 2 * keys + h * dv, dv, gv.data),
                        ("dbeta", &db, h, 1, gb),
                        ("dlog", &dl, h, 1, gl),
                    ] {
                        assert_close(
                            &format!("{name} row={row} head={h}"),
                            &block(actual, row, count, col, n).data,
                            &expected,
                            2e-4,
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn gated_delta_backward_matches_cpu_or_skips_without_device() {
        // Include a whole chunk, a one-row tail, a nearly full tail,
        // and a sequence shorter than one chunk. The second sequence
        // always has padding, including a completely masked tail at 129.
        check_layer_backward(&[
            (4, 2, 8, 12, 150),
            (0, 2, 8, 12, 150),
            (4, 10, 64, 128, 128),
            (4, 10, 64, 128, 129),
            (4, 16, 64, 128, 129),
            (4, 10, 64, 128, 127),
            (4, 10, 64, 128, 35),
            // The smaller full-chunk SM86 specialization.
            (4, 4, 32, 96, 128),
        ]);
    }

    /// Keep the full aggregate check separate from the strided recurrence
    /// check. The unscaled weight sum spans 1,538 rows in this stress case.
    #[test]
    fn long_gated_delta_weight_gradients_match_cpu_or_skip_without_device() {
        check_layer_backward(&[(4, 10, 64, 128, 769)]);
    }

    fn check_layer_backward(cases: &[(usize, usize, usize, usize, usize)]) {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        let gdn = Gdn::new(&context).unwrap();
        for &(conv_size, n_heads, key_dim, value_dim, seq_len) in cases {
            let config = GatedDeltaConfig {
                n_heads,
                key_dim,
                value_dim,
                conv_size,
                gate_rank: 4,
                chunk: 64,
            };
            let d_model = 16;
            let mut layer = GatedDeltaNet::new(&config, d_model, &mut StdRng::seed_from_u64(6));
            layer.decay_bias.value.data = [0.5, -1.0].repeat(n_heads / 2);
            let rows = seq_len * 2;
            let valid: Vec<bool> = (0..rows).map(|r| r < rows - 20).collect();
            let layout = Layout {
                seq_len: Some(seq_len),
                valid: Some(&valid),
            };
            let input = matrix(rows, d_model, 22);
            let grad_output = matrix(rows, d_model, 23);
            let device = DeviceGatedDelta::upload(&gdn.gpu, &layer).unwrap();
            let (host_output, cache) = layer.forward_train(&input, layout).unwrap();
            let host_input = layer.backward(&cache, &grad_output).unwrap();

            let dinput = gdn.gpu.upload(&input.data).unwrap();
            let (output, acts) = gdn.forward(&device, &dinput, rows, layout).unwrap();
            let mut grads = device.gradient_buffers(&gdn.gpu, false).unwrap();
            let grad_input = gdn
                .backward(
                    &device,
                    &mut grads,
                    None,
                    &acts,
                    &dinput,
                    &gdn.gpu.upload(&grad_output.data).unwrap(),
                    rows,
                    layout,
                )
                .unwrap();
            let down = |b: &CudaSlice<f32>| gdn.gpu.download(b).unwrap();
            let tol = 2e-4;
            let label =
                |name: &str| format!("conv {conv_size}, seq {seq_len}, dk {key_dim}: {name}");
            assert_close(&label("output"), &down(&output), &host_output.data, tol);
            assert_close(&label("input"), &down(&grad_input), &host_input.data, tol);
            let qkv = [&layer.query, &layer.key, &layer.value]
                .iter()
                .flat_map(|l| l.weight.grad.data.clone())
                .collect::<Vec<_>>();
            assert_relative(&label("qkv"), &down(&grads.qkv), &qkv, tol);
            for (name, device, host) in [
                ("decay", &grads.decay, &layer.decay.weight.grad.data),
                ("write", &grads.write, &layer.write.weight.grad.data),
                ("decay_bias", &grads.decay_bias, &layer.decay_bias.grad.data),
                (
                    "decay_scale",
                    &grads.decay_scale,
                    &layer.decay_scale.grad.data,
                ),
                ("conv", &grads.conv, &layer.conv.grad.data),
                (
                    "gate_down",
                    &grads.gate_down,
                    &layer.gate_down.weight.grad.data,
                ),
                ("gate_up", &grads.gate_up, &layer.gate_up.weight.grad.data),
                ("norm", &grads.norm, &layer.output_norm.weight.grad.data),
                ("output", &grads.output, &layer.output.weight.grad.data),
            ] {
                if name == "conv" && conv_size == 0 {
                    continue;
                }
                assert_relative(&label(name), &down(device), host, tol);
            }
        }
    }
}
