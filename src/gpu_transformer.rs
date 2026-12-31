//! CUDA acceleration for the transformer path.
//!
//! Scope: the device *plumbing*, plus the per-module acceleration the cached
//! decode path uses. Every projection ([`Linear`](crate::param::Linear)), the
//! tied output projection, the embedding gather and scatter, and the two
//! attention score matmuls run on the device here, one host round trip per
//! call, because the host operation that follows needs the values.
//!
//! Training does not take that path. `gpu_model` keeps the
//! activations device-resident for a whole batched forward and backward and
//! runs RoPE, RMSNorm, the causal softmax, SwiGLU and the MoE router as fused
//! kernels, using the [`GpuContext`], [`DeviceParam`] and GEMM helpers defined
//! below. What is left in this module is decode, where one token at a time
//! makes a fused path pointless.
//!
//! Two conventions are worth knowing before reading further.
//!
//! * Device gradients are stored **negated**, as `-dL/dw`. The `adam` and `sgd`
//!   PTX kernels are shared with [`crate::cuda_training`], which serves
//!   [`Network`](crate::network::Network) and its "add the gradient" update
//!   rule. Negating in the gradient GEMM's `alpha` costs nothing and lets both
//!   paths use one kernel.
//! * A device operation cannot return an error: `Linear::forward` and friends
//!   are infallible by signature. Instead the context is *poisoned*, the
//!   operation yields zeros, and the next fallible boundary
//!   ([`TransformerLm::forward_train`](crate::transformer::TransformerLm::forward_train),
//!   `backward`, `train_step`, `sync_from_device`) returns the recorded
//!   [`NetworkError::Cuda`]. Nothing falls back to the CPU silently.

#[path = "cuda_autotune.rs"]
mod autotune;
#[path = "spark_fp8_weights.rs"]
pub(crate) mod fp8_weights;
pub use fp8_weights::SparkFragments;
#[path = "spark_fp8_profile.rs"]
pub mod fp8_profile;
#[path = "spark_fp8.rs"]
pub(crate) mod spark_fp8;
use crate::activations::softmax;
use crate::cuda_training::{cfg, cuda_alloc_err, cuda_err, device_context};
use crate::matrix::Matrix;
use crate::network::NetworkError;
use crate::optimizers::Optimizer;
use cudarc::cublas::{
    CudaBlas, Gemm, GemmConfig, StridedBatchedConfig, result as cublas, sys as cublas_sys,
    sys::cublasOperation_t,
};
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, CudaView, DevicePtr, DevicePtrMut, LaunchConfig,
    PushKernelArg,
};
pub use spark_fp8::{
    enable as enable_spark_fp8, finish as finish_fp8, verify_products as verify_fp8_products,
    with_disabled as with_spark_fp8_disabled,
};
use std::any::TypeId;
use std::sync::{Arc, Mutex};

pub(crate) struct ImageTrainKernels {
    pub(crate) gn_stats: CudaFunction,
    pub(crate) gn_apply: CudaFunction,
    pub(crate) gn_bwd_stats: CudaFunction,
    pub(crate) gn_bwd_apply: CudaFunction,
    pub(crate) mul: CudaFunction,
    pub(crate) silu: CudaFunction,
    pub(crate) silu_bwd: CudaFunction,
    pub(crate) ssm_fwd: CudaFunction,
    pub(crate) ssm_bwd: CudaFunction,
    pub(crate) gap_fwd: CudaFunction,
    pub(crate) gap_bwd: CudaFunction,
    pub(crate) bn_finish: CudaFunction,
    pub(crate) bn_apply: CudaFunction,
    pub(crate) bn_bwd_apply: CudaFunction,
    pub(crate) col_sums: CudaFunction,
    pub(crate) upsample: CudaFunction,
    pub(crate) upsample_bwd: CudaFunction,
    pub(crate) copy_channels: CudaFunction,
    pub(crate) maxpool: CudaFunction,
    pub(crate) maxpool_bwd: CudaFunction,
    pub(crate) add: CudaFunction,
    pub(crate) dw_fwd: CudaFunction,
    pub(crate) dw_bwd_input: CudaFunction,
    pub(crate) dw_bwd_weight: CudaFunction,
    pub(crate) film: CudaFunction,
    pub(crate) film_bwd: CudaFunction,
    pub(crate) swap_axes: CudaFunction,
}

/// One device, its stream, cuBLAS handle and the kernels the transformer uses.
///
/// Shared by every parameter of one model, so a session uploads weights once
/// and keeps them resident until [`TransformerLm::to_cpu`](crate::transformer::TransformerLm::to_cpu).
pub struct GpuContext {
    pub device: usize,
    pub(crate) stream: Arc<CudaStream>,
    pub(crate) blas: CudaBlas,
    pub(crate) bf16_swiglu: bool,
    autotune: Option<std::sync::Mutex<autotune::Plans>>,
    /// Set by [`GpuContext::with_precision`]. Read by the training step, which
    /// runs the LM head in bf16 when it is on.
    pub(crate) mixed_precision: bool,
    /// Set by [`GpuContext::half_accumulate`]. Narrow operands are then FP16
    /// rather than BF16 and the accumulator is FP16 too.
    pub(crate) half_accumulate: bool,
    adam: CudaFunction,
    adam8: CudaFunction,
    lion: CudaFunction,
    sgd: CudaFunction,
    scale: CudaFunction,
    gather: CudaFunction,
    scatter: CudaFunction,
    im2col_train: CudaFunction,
    im2col_bf16: CudaFunction,
    col2im_train: CudaFunction,
    col2im_bf16: CudaFunction,
    bias_act: CudaFunction,
    bias_act4: CudaFunction,
    fill: CudaFunction,
    /// The group norm and SiLU kernels `conv`'s device layers launch.
    pub(crate) image: ImageTrainKernels,
    /// Host-device copies through [`GpuContext::upload`] and
    /// [`GpuContext::download`], which is how a test proves a chain of device
    /// layers never leaves the card.
    transfers: std::sync::atomic::AtomicUsize,
    /// The fused kernels the device-resident training path uses.
    pub(crate) model: crate::gpu_model::ModelKernels,
    /// The fused attention kernel, present only on Ampere and later. `None`
    /// leaves attention on the three-kernel cuBLAS path.
    pub(crate) flash: Option<crate::cuda_flash::FlashKernels>,
    /// The sm_89+ FP8 GEMM (`cuda_fp8`), loaded only when
    /// `RUSTING_BRAIN_FP8_MMA` is set on such a device; `None` keeps FP8
    /// weights on the widen-then-cuBLAS path. UNVERIFIED on sm_89 / sm_120.
    pub(crate) fp8_gemm: Option<cudarc::driver::CudaFunction>,
    /// RoPE tables, uploaded on first use and shared by every layer.
    pub(crate) rope: Mutex<Option<Arc<crate::gpu_model::DeviceRope>>>,
    /// Packed weights a [`Decoder`](crate::transformer::Decoder) lent for the
    /// call in progress, see [`crate::gpu_model::DeviceKv`].
    pub(crate) packs: Mutex<Option<crate::gpu_model::PackMemo>>,
    /// Set while a decoder in int8 mode lends its memo: its projections are
    /// packed as int8, see [`crate::gpu_model::Gpu::decode_pack`].
    pub(crate) int8_decode: std::sync::atomic::AtomicBool,
    /// First CUDA failure seen by an infallible operation.
    poison: Mutex<Option<String>>,
}

impl std::fmt::Debug for GpuContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuContext")
            .field("device", &self.device)
            .finish()
    }
}

impl GpuContext {
    pub(crate) fn can_fuse_sgd(&self) -> bool {
        self.autotune.is_some()
            && self.mixed_precision
            && !self.half_accumulate
            && spark_fp8::mode().is_none()
    }

    /// Fails closed: no device, no cuBLAS or no kernels means an error, never a
    /// quiet CPU fallback.
    pub fn new(device: usize) -> Result<Arc<Self>, NetworkError> {
        Self::with_precision(device, false)
    }

    /// A context whose narrow GEMMs read FP16 operands and accumulate in FP16.
    ///
    /// The image path uses it. A consumer Ampere card runs its tensor cores at
    /// half rate when the accumulator is FP32, and FP16's eleven mantissa bits
    /// pay back what the narrow accumulator loses, so the same arithmetic is
    /// about 1.7x quicker for the same measured error. Training does not use
    /// it: BF16's exponent range is what keeps gradients from flushing to
    /// zero, and that is worth more there than the rate.
    pub(crate) fn half_accumulate(device: usize) -> Result<Arc<Self>, NetworkError> {
        let mut context = Self::with_precision(device, false)?;
        Arc::get_mut(&mut context)
            .expect("a context this function just built is unshared")
            .half_accumulate = true;
        Ok(context)
    }

    /// As [`GpuContext::new`], but `mixed_precision` lets cuBLAS run its GEMMs
    /// on the tensor cores in TF32. See
    /// [`TransformerBuilder::mixed_precision`](crate::transformer::TransformerBuilder::mixed_precision)
    /// for what that costs in accuracy.
    pub fn with_precision(device: usize, mixed_precision: bool) -> Result<Arc<Self>, NetworkError> {
        let (context, module) = device_context(device)?;
        // The stream holds its own reference to the context, so the context is
        // not kept here; the module is cached per process by `device_context`.
        // The legacy default stream orders every context's work on the device,
        // so cudarc stays out of multi-stream mode and skips its per-argument
        // event waits, which cost more host time than a decode token's kernels.
        let stream = context.default_stream();
        let blas = CudaBlas::new(stream.clone()).map_err(cuda_err("cuBLAS initialization"))?;
        if mixed_precision {
            // Storage and accumulation stay FP32; only the multiplier inputs
            // are rounded to TF32's 10-bit mantissa inside the tensor cores.
            let status = unsafe {
                cudarc::cublas::sys::cublasSetMathMode(
                    *blas.handle(),
                    cudarc::cublas::sys::cublasMath_t::CUBLAS_TF32_TENSOR_OP_MATH,
                )
            };
            if status != cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                return Err(NetworkError::Cuda(format!(
                    "cuBLAS rejected the TF32 math mode: {status:?}"
                )));
            }
        }
        let get = |name: &str| {
            module
                .load_function(name)
                .map_err(cuda_err("CUDA kernel lookup"))
        };
        Ok(Arc::new(Self {
            device,
            stream,
            blas,
            bf16_swiglu: std::env::var("RB_CUDA_BF16_SWIGLU").as_deref() == Ok("1"),
            autotune: autotune::enabled(),
            mixed_precision,
            half_accumulate: false,
            adam: get("adam")?,
            adam8: get("adam8")?,
            lion: get("lion")?,
            sgd: get("sgd")?,
            scale: get("scale_inplace")?,
            gather: get("gather_rows")?,
            scatter: get("scatter_rows_neg")?,
            im2col_train: get("im2col_train")?,
            im2col_bf16: get("im2col_bf16")?,
            col2im_train: get("col2im_train")?,
            col2im_bf16: get("col2im_bf16")?,
            bias_act: get("bias_act")?,
            bias_act4: get("bias_act4")?,
            fill: get("fill_f32")?,
            image: ImageTrainKernels {
                gn_stats: get("gn_stats")?,
                gn_apply: get("gn_apply")?,
                gn_bwd_stats: get("gn_bwd_stats")?,
                gn_bwd_apply: get("gn_bwd_apply")?,
                mul: get("mul_f32")?,
                silu: get("silu_f32")?,
                silu_bwd: get("silu_bwd_f32")?,
                ssm_fwd: get("ssm_fwd")?,
                ssm_bwd: get("ssm_bwd")?,
                gap_fwd: get("gap_fwd")?,
                gap_bwd: get("gap_bwd")?,
                bn_finish: get("bn_finish")?,
                bn_apply: get("bn_apply")?,
                bn_bwd_apply: get("bn_bwd_apply")?,
                col_sums: get("col_sums")?,
                upsample: get("upsample_nearest")?,
                upsample_bwd: get("upsample_nearest_bwd")?,
                copy_channels: get("copy_channels")?,
                maxpool: get("maxpool_same")?,
                maxpool_bwd: get("maxpool_same_bwd")?,
                add: get("add_f32")?,
                dw_fwd: get("dw_fwd")?,
                dw_bwd_input: get("dw_bwd_input")?,
                dw_bwd_weight: get("dw_bwd_weight")?,
                film: get("film")?,
                film_bwd: get("film_bwd")?,
                swap_axes: get("swap_axes")?,
            },
            transfers: std::sync::atomic::AtomicUsize::new(0),
            model: crate::gpu_model::ModelKernels::load(&module)?,
            flash: crate::cuda_flash::flash_kernels(device, &context),
            fp8_gemm: crate::cuda_fp8::enabled()
                .then(|| crate::cuda_fp8::load(&context))
                .flatten(),
            rope: Mutex::new(None),
            packs: Mutex::new(None),
            int8_decode: std::sync::atomic::AtomicBool::new(false),
            poison: Mutex::new(None),
        }))
    }

    /// Records the first failure of an operation that has no way to return one.
    pub(crate) fn poison(&self, error: NetworkError) {
        if let Ok(mut slot) = self.poison.lock() {
            slot.get_or_insert_with(|| error.to_string());
        }
    }

    pub(crate) fn guard<T>(&self, result: Result<T, NetworkError>, fallback: T) -> T {
        match result {
            Ok(value) => value,
            Err(error) => {
                self.poison(error);
                fallback
            }
        }
    }

    /// `Ok(())` unless a device operation failed since the last check, in which
    /// case the failure is reported and cleared.
    /// Blocks until every launch on this context's stream has retired.
    ///
    /// Only timing code needs this: the training path is already ordered by
    /// the single stream, and its host round-trips synchronize implicitly.
    pub fn synchronize(&self) -> Result<(), NetworkError> {
        self.stream
            .synchronize()
            .map_err(cuda_err("stream synchronize"))
    }

    pub fn check(&self) -> Result<(), NetworkError> {
        let taken = self.poison.lock().ok().and_then(|mut slot| slot.take());
        match taken {
            None => Ok(()),
            Some(message) => Err(NetworkError::Cuda(message)),
        }
    }

    pub(crate) fn upload(&self, matrix: &Matrix) -> Result<CudaSlice<f32>, NetworkError> {
        self.count_transfer();
        self.stream.clone_htod(&matrix.data).map_err(cuda_alloc_err(
            "host to device copy",
            std::mem::size_of_val(&matrix.data[..]),
        ))
    }

    pub(crate) fn download(
        &self,
        source: &CudaSlice<f32>,
        target: &mut Matrix,
    ) -> Result<(), NetworkError> {
        self.count_transfer();
        self.stream
            .memcpy_dtoh(source, &mut target.data)
            .map_err(cuda_err("device to host copy"))
    }

    fn count_transfer(&self) {
        self.transfers
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// How many times [`GpuContext::upload`] and [`GpuContext::download`] ran.
    #[cfg(test)]
    pub(crate) fn transfers(&self) -> usize {
        self.transfers.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// `len` copies of `value`.
    pub(crate) fn filled(&self, len: usize, value: f32) -> Result<CudaSlice<f32>, NetworkError> {
        let mut out = self.zeros(len)?;
        let n = len as i32;
        unsafe {
            self.stream
                .launch_builder(&self.fill)
                .arg(&mut out)
                .arg(&n)
                .arg(&value)
                .launch(cfg(len))
                .map_err(cuda_err("fill kernel"))?;
        }
        Ok(out)
    }

    /// Adds `bias[cols]` to every row of `rows[.., cols]`.
    pub(crate) fn add_bias_rows(
        &self,
        rows: &mut CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        cols: usize,
    ) -> Result<(), NetworkError> {
        self.add_bias_rows_then(rows, bias, cols, false)
    }

    /// [`GpuContext::add_bias_rows`], then SiLU under `silu`, in one pass.
    pub(crate) fn add_bias_rows_then(
        &self,
        rows: &mut CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        cols: usize,
        silu: bool,
    ) -> Result<(), NetworkError> {
        let len = rows.len();
        let act = 4 * silu as i32;
        if cols.is_multiple_of(4) {
            let (n4, cols4) = ((len / 4) as i32, (cols / 4) as i32);
            unsafe {
                self.stream
                    .launch_builder(&self.bias_act4)
                    .arg(rows)
                    .arg(bias)
                    .arg(&n4)
                    .arg(&cols4)
                    .arg(&act)
                    .launch(cfg(len / 4))
                    .map_err(cuda_err("bias kernel"))?;
            }
            return Ok(());
        }
        let (count, cols) = ((len / cols) as i32, cols as i32);
        unsafe {
            self.stream
                .launch_builder(&self.bias_act)
                .arg(rows)
                .arg(bias)
                .arg(&count)
                .arg(&cols)
                .arg(&act)
                .launch(cfg(len))
                .map_err(cuda_err("bias kernel"))?;
        }
        Ok(())
    }

    pub(crate) fn zeros(&self, len: usize) -> Result<CudaSlice<f32>, NetworkError> {
        self.stream
            .alloc_zeros::<f32>(len)
            .map_err(cuda_alloc_err("device allocation", len * 4))
    }

    /// [`GpuContext::zeros`] without the memset, for a buffer the next
    /// kernel writes in full: an inference pass zeroed a few hundred of
    /// these per image.
    pub(crate) fn uninit(&self, len: usize) -> Result<CudaSlice<f32>, NetworkError> {
        // SAFETY: every caller hands the buffer straight to a kernel or a
        // GEMM with beta 0 that writes each element before anything reads it.
        unsafe { self.stream.alloc::<f32>(len) }
            .map_err(cuda_alloc_err("device allocation", len * 4))
    }

    /// One row per output pixel, holding every input value that pixel's kernel
    /// reads, built on the device from a device-resident input.
    ///
    /// `input` is `[batch * height * width, channels]`; the result is
    /// `[batch * out_height * out_width, channels * kernel * kernel]`. The
    /// column matrix is the largest buffer a convolution touches -- nine times
    /// the input for a 3x3 kernel -- and this is what keeps it from crossing
    /// the bus twice per layer.
    pub(crate) fn im2col(
        &self,
        input: &CudaSlice<f32>,
        shape: &crate::conv::ConvGeometry,
    ) -> Result<CudaSlice<f32>, NetworkError> {
        let mut columns = self.uninit(shape.column_elements())?;
        // A float4 a thread when the channels come in fours; see the kernel.
        let threads = match shape.channels % 4 {
            0 => columns.len() / 4,
            _ => columns.len(),
        };
        self.launch_conv(
            &self.im2col_train,
            &mut columns,
            input,
            shape,
            threads,
            "im2col kernel",
        )?;
        Ok(columns)
    }

    /// [`GpuContext::im2col`] rounded to bf16, two bytes an entry, for a GEMM
    /// that rounds its operands to bf16 anyway.
    pub(crate) fn im2col_bf16(
        &self,
        input: &CudaSlice<f32>,
        shape: &crate::conv::ConvGeometry,
    ) -> Result<CudaSlice<u8>, NetworkError> {
        let len = shape.column_elements();
        let mut columns = self.uninit_bytes(2 * len)?;
        let threads = match shape.channels % 4 {
            0 => len / 4,
            _ => len,
        };
        self.launch_conv(
            &self.im2col_bf16,
            &mut columns,
            input,
            shape,
            threads,
            "bf16 im2col kernel",
        )?;
        Ok(columns)
    }

    /// `values` rounded to bf16, two bytes a value.
    pub(crate) fn bf16_bytes(
        &self,
        values: &CudaSlice<f32>,
    ) -> Result<CudaSlice<u8>, NetworkError> {
        let n = values.len();
        let mut out = self.uninit_bytes(2 * n)?;
        unsafe {
            self.stream
                .launch_builder(&self.model.to_bf16)
                .arg(&mut out)
                .arg(values)
                .arg(&(n as i32))
                .launch(cfg(n))
                .map_err(cuda_err("BF16 cast kernel"))?;
        }
        Ok(out)
    }

    fn uninit_bytes(&self, len: usize) -> Result<CudaSlice<u8>, NetworkError> {
        // SAFETY: as `uninit`, every caller writes each byte first.
        unsafe { self.stream.alloc::<u8>(len) }.map_err(cuda_alloc_err("device allocation", len))
    }

    /// The transpose of [`GpuContext::im2col`]: column gradients summed back
    /// onto the input pixels the patches overlapped on.
    pub(crate) fn col2im(
        &self,
        columns: &CudaSlice<f32>,
        shape: &crate::conv::ConvGeometry,
    ) -> Result<CudaSlice<f32>, NetworkError> {
        // The kernel gathers each input pixel's sum and writes it once.
        let mut grad = self.uninit(shape.input_elements())?;
        self.launch_conv(
            &self.col2im_train,
            &mut grad,
            columns,
            shape,
            shape.input_elements(),
            "col2im kernel",
        )?;
        Ok(grad)
    }

    /// [`GpuContext::col2im`] over bf16 column gradients.
    pub(crate) fn col2im_bf16(
        &self,
        columns: &CudaSlice<u8>,
        shape: &crate::conv::ConvGeometry,
    ) -> Result<CudaSlice<f32>, NetworkError> {
        let mut grad = self.uninit(shape.input_elements())?;
        self.launch_conv(
            &self.col2im_bf16,
            &mut grad,
            columns,
            shape,
            // A thread a float4 when the channels come in fours; see the kernel.
            match shape.channels % 4 {
                0 => shape.input_elements() / 4,
                _ => shape.input_elements(),
            },
            "bf16 col2im kernel",
        )?;
        Ok(grad)
    }

    /// Both kernels take the same arguments and are launched over their own
    /// destination, so they share one launch.
    fn launch_conv<D, S>(
        &self,
        kernel: &CudaFunction,
        destination: &mut CudaSlice<D>,
        source: &CudaSlice<S>,
        shape: &crate::conv::ConvGeometry,
        threads: usize,
        stage: &'static str,
    ) -> Result<(), NetworkError> {
        let dimensions = [
            shape.batch,
            shape.channels,
            shape.height,
            shape.width,
            shape.kernel,
            shape.stride,
            shape.padding,
            shape.out_height,
            shape.out_width,
        ]
        .map(|value| value as i32);
        unsafe {
            let mut launch = self.stream.launch_builder(kernel);
            launch.arg(destination).arg(source);
            for value in &dimensions {
                launch.arg(value);
            }
            launch.launch(cfg(threads)).map_err(cuda_err(stage))?;
        }
        Ok(())
    }

    /// Softmaxed attention weights per head plus the merged head outputs.
    ///
    /// The two score matmuls run on the device; the causal mask and the softmax
    /// between them run on the host, which is why every head round-trips. Row
    /// `i` of a head's weights may attend up to absolute position
    /// `position_offset + i`, and masked entries are left at zero exactly as the
    /// CPU path leaves them.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        queries: &Matrix,
        keys: &Matrix,
        values: &Matrix,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        position_offset: usize,
        keep_probabilities: bool,
    ) -> Result<(Vec<Matrix>, Matrix), NetworkError> {
        let tokens = queries.rows;
        let history = keys.rows;
        let group_size = num_heads / num_kv_heads;
        let scale = (head_dim as f32).sqrt().recip();

        let device_queries = self.upload(queries)?;
        let device_keys = self.upload(keys)?;
        let device_values = self.upload(values)?;
        let mut device_scores = self.zeros(tokens * history)?;
        let mut device_merged = self.zeros(tokens * num_heads * head_dim)?;

        let mut probabilities = Vec::with_capacity(if keep_probabilities { num_heads } else { 0 });
        let mut scores = Matrix::new(tokens, history);

        for head in 0..num_heads {
            let query_base = head * head_dim;
            let kv_base = (head / group_size) * head_dim;

            // scores[tokens, history] = scale * Q_head . K_head^T
            gemm_rhs_transposed(
                self,
                &device_queries.slice(query_base..),
                queries.cols,
                &device_keys.slice(kv_base..),
                keys.cols,
                &mut device_scores.slice_mut(0..),
                history,
                tokens,
                history,
                head_dim,
                scale,
                0.0,
            )?;
            self.download(&device_scores, &mut scores)?;

            for query in 0..tokens {
                let visible = position_offset + query + 1;
                let row = scores.row_mut(query);
                softmax(&mut row[..visible]);
                row[visible..].fill(0.0);
            }

            self.stream
                .memcpy_htod(&scores.data, &mut device_scores)
                .map_err(cuda_err("host to device copy"))?;

            // merged[:, head] = probabilities . V_head
            gemm_plain(
                self,
                &device_scores.slice(0..),
                history,
                &device_values.slice(kv_base..),
                values.cols,
                &mut device_merged.slice_mut(query_base..),
                num_heads * head_dim,
                tokens,
                head_dim,
                history,
                1.0,
                0.0,
            )?;

            if keep_probabilities {
                probabilities.push(scores.clone());
            }
        }

        let mut merged = Matrix::new(tokens, num_heads * head_dim);
        self.download(&device_merged, &mut merged)?;
        Ok((probabilities, merged))
    }
}

/// A [`Param`](crate::param::Param) mirrored on the device.
///
/// The host copy of the value goes stale as soon as the first device optimizer
/// step runs; [`TransformerLm::sync_from_device`](crate::transformer::TransformerLm::sync_from_device)
/// is what makes it current again.
pub struct DeviceParam {
    context: Arc<GpuContext>,
    rows: usize,
    cols: usize,
    value: CudaSlice<f32>,
    /// `-dL/dw`, see the module documentation.
    negated_grad: CudaSlice<f32>,
    /// Whether anything has written `negated_grad` since the last optimizer
    /// step. A step leaves the buffer holding its stale gradient rather than
    /// zeroing it, because the first writer of the next step can overwrite it;
    /// that spares the run a pass over every parameter once per step.
    grad_dirty: bool,
    /// Only armed during an indivisible, single-batch SGD update. The first
    /// eligible gradient product writes W - lr * dW to negated_grad. Keep W
    /// intact for shared layers and checkpoint recomputation until step().
    pub(crate) fused_sgd: Option<f32>,
    staged: bool,
    moment1: CudaSlice<f32>,
    moment2: CudaSlice<f32>,
    /// The Adam moments at one byte each, in place of `moment1` and
    /// `moment2`, after [`DeviceParam::set_8bit_moments`]. The two FP32
    /// buffers are then one-element placeholders.
    moments8: Option<Moments8>,
    /// Set by [`DeviceParam::set_momentum_only`] for a weight
    /// [`Optimizer::Muon`] orthogonalizes: `moment1` is the (negated) Muon
    /// momentum in FP32, `moment2` a one-element placeholder, and 8-bit state
    /// does not apply.
    momentum_only: bool,
    /// The Muon momentum as BF16, in place of `moment1` (then a one-element
    /// placeholder), after [`DeviceParam::set_bf16_momentum`]. Widened to
    /// FP32 for the step and narrowed back after the momentum update.
    momentum16: Option<CudaSlice<half::bf16>>,
    /// Whether the parameter is held for its value alone. A frozen parameter
    /// is what a LoRA adapter leaves behind, and the point of freezing is that
    /// its gradient and both Adam moments never get allocated, so the base
    /// model costs one weight-sized device buffer to train with rather than
    /// four.
    frozen: bool,
    /// The weight as int8 with one scale per row, in place of `value`, for a
    /// frozen LoRA base after
    /// [`TransformerLm::quantize_lora_base`](crate::transformer::TransformerLm::quantize_lora_base).
    /// `value` is then a one-element placeholder; the only reader is the
    /// weight pack, which dequantizes these.
    int8: Option<(CudaSlice<i8>, CudaSlice<f32>)>,
    /// The same for a 4-bit base: packed indices, block scales and the
    /// codebook's 16 levels, see [`crate::quantized::Quantized::parts_4bit`].
    four_bit: Option<(CudaSlice<u8>, CudaSlice<f32>, CudaSlice<f32>)>,
}

/// Values per scale in 8-bit optimizer state, and the threads per block of
/// the `adam8` kernel, which reduces each block's largest magnitude itself.
const STATE_BLOCK: usize = 256;

/// The two Adam moments as byte codes, one FP32 scale per block of
/// [`STATE_BLOCK`] values, and the 256-level map each code indexes: signed
/// for the first moment, unsigned for the second.
struct Moments8 {
    codes: [CudaSlice<u8>; 2],
    absmax: [CudaSlice<f32>; 2],
    maps: [CudaSlice<f32>; 2],
}

fn duplicate<T: cudarc::driver::DeviceRepr>(
    stream: &Arc<CudaStream>,
    source: &CudaSlice<T>,
) -> CudaSlice<T> {
    stream
        .clone_dtod(source)
        .unwrap_or_else(|_| panic!("CUDA allocation failed while cloning a parameter"))
}

/// bitsandbytes' dynamic quantization map: seven decades from 1e-6 to 1, each
/// split linearly, plus zero and one, sorted. The signed map spends half its
/// levels on negatives, the unsigned map twice the levels per decade.
fn dynamic_map(signed: bool) -> Vec<f32> {
    let mut map = vec![0.0f32, 1.0];
    for decade in 0..7 {
        let items = if signed {
            1usize << decade
        } else {
            2usize << decade
        };
        let scale = 10f32.powi(decade - 6);
        for item in 0..items {
            // The midpoints of `items` equal steps over [0.1, 1].
            let mean = 0.1 + 0.9 * (item as f32 + 0.5) / items as f32;
            map.push(scale * mean);
            if signed {
                map.push(-scale * mean);
            }
        }
    }
    // Optional wider dynamic range for v. A gradient 1e-4 of its block
    // maximum has a square 1e-8 as large. Rounding v to zero while m is
    // nonzero can leave the next Adam step divided by epsilon alone.
    if !signed && std::env::var_os("SPARK_ADAM8_RMS").is_some() {
        for v in &mut map {
            *v *= *v;
        }
    }
    map.sort_by(f32::total_cmp);
    map
}

/// The index of the level in the sorted `map` nearest `value`, the lower one
/// on a tie. The `adam8` kernel's `nearest8` searches the same way.
fn nearest_code(map: &[f32], value: f32) -> u8 {
    let mut code = 0;
    let mut step = 128;
    while step > 0 {
        if code + step < 256 && map[code + step] <= value {
            code += step;
        }
        step >>= 1;
    }
    if code < 255 && map[code + 1] - value < value - map[code] {
        code += 1;
    }
    code as u8
}

fn quantize8(values: &[f32], map: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let mut codes = Vec::with_capacity(values.len());
    let mut absmax = Vec::with_capacity(values.len().div_ceil(STATE_BLOCK));
    for block in values.chunks(STATE_BLOCK) {
        let largest = block
            .iter()
            .fold(0.0f32, |largest, value| largest.max(value.abs()));
        absmax.push(largest);
        codes.extend(block.iter().map(|&value| match largest > 0.0 {
            true => nearest_code(map, value / largest),
            false => nearest_code(map, 0.0),
        }));
    }
    (codes, absmax)
}

fn dequantize8(codes: &[u8], absmax: &[f32], map: &[f32]) -> Vec<f32> {
    codes
        .iter()
        .enumerate()
        .map(|(index, &code)| map[code as usize] * absmax[index / STATE_BLOCK])
        .collect()
}

impl std::fmt::Debug for DeviceParam {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceParam")
            .field("device", &self.context.device)
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .finish()
    }
}

impl Clone for DeviceParam {
    /// Device-to-device, so a cloned model keeps its residency rather than
    /// silently dropping back to the host.
    fn clone(&self) -> Self {
        let copy = |source: &CudaSlice<f32>| {
            self.context
                .stream
                .clone_dtod(source)
                .map_err(cuda_err("device to device copy"))
        };
        let fallback = |len: usize| self.context.stream.alloc_zeros::<f32>(len).ok();
        let mut slices = Vec::with_capacity(4);
        for source in [
            &self.value,
            &self.negated_grad,
            &self.moment1,
            &self.moment2,
        ] {
            match copy(source) {
                Ok(slice) => slices.push(Some(slice)),
                Err(error) => {
                    self.context.poison(error);
                    slices.push(fallback(self.rows * self.cols));
                }
            }
        }
        let mut take = |index: usize| {
            slices[index]
                .take()
                .unwrap_or_else(|| panic!("CUDA allocation failed while cloning a parameter"))
        };
        let stream = &self.context.stream;
        fn failed() -> ! {
            panic!("CUDA allocation failed while cloning a parameter")
        }
        let int8 = self.int8.as_ref().map(|(bytes, scales)| {
            match (stream.clone_dtod(bytes), stream.clone_dtod(scales)) {
                (Ok(bytes), Ok(scales)) => (bytes, scales),
                _ => failed(),
            }
        });
        let four_bit = self.four_bit.as_ref().map(|(packed, scales, levels)| {
            match (
                stream.clone_dtod(packed),
                stream.clone_dtod(scales),
                stream.clone_dtod(levels),
            ) {
                (Ok(packed), Ok(scales), Ok(levels)) => (packed, scales, levels),
                _ => failed(),
            }
        });
        Self {
            context: self.context.clone(),
            rows: self.rows,
            cols: self.cols,
            value: take(0),
            negated_grad: take(1),
            fused_sgd: None,
            staged: false,
            grad_dirty: self.grad_dirty,
            moment1: take(2),
            moment2: take(3),
            frozen: self.frozen,
            momentum_only: self.momentum_only,
            momentum16: self
                .momentum16
                .as_ref()
                .map(|momentum| duplicate(stream, momentum)),
            moments8: self.moments8.as_ref().map(|state| Moments8 {
                codes: state.codes.each_ref().map(|codes| duplicate(stream, codes)),
                absmax: state
                    .absmax
                    .each_ref()
                    .map(|absmax| duplicate(stream, absmax)),
                maps: state.maps.each_ref().map(|map| duplicate(stream, map)),
            }),
            int8,
            four_bit,
        }
    }
}

impl DeviceParam {
    pub(crate) fn new(
        context: Arc<GpuContext>,
        value: &Matrix,
        frozen: bool,
    ) -> Result<Self, NetworkError> {
        // A frozen parameter never takes a gradient or an optimizer step, so
        // the three training buffers are placeholders rather than weights.
        let len = if frozen { 1 } else { value.data.len() };
        Ok(Self {
            rows: value.rows,
            cols: value.cols,
            value: context.upload(value)?,
            negated_grad: context.zeros(len)?,
            fused_sgd: None,
            staged: false,
            grad_dirty: false,
            moment1: context.zeros(len)?,
            moment2: context.zeros(len)?,
            moments8: None,
            momentum_only: false,
            momentum16: None,
            frozen,
            int8: None,
            four_bit: None,
            context,
        })
    }

    /// A frozen weight held as int8 or 4-bit, uploaded byte for byte from
    /// the host's [`Quantized`](crate::quantized::Quantized) copy.
    pub(crate) fn new_quantized(
        context: Arc<GpuContext>,
        weight: &crate::quantized::Quantized,
        rows: usize,
        cols: usize,
    ) -> Result<Self, NetworkError> {
        fn upload<T: cudarc::driver::DeviceRepr>(
            context: &GpuContext,
            host: &[T],
        ) -> Result<CudaSlice<T>, NetworkError> {
            context.stream.clone_htod(host).map_err(cuda_alloc_err(
                "host to device copy",
                std::mem::size_of_val(host),
            ))
        }
        let (int8, four_bit) = match (weight.parts(), weight.parts_4bit()) {
            (Some((bytes, scales)), _) => (
                Some((upload(&context, bytes)?, upload(&context, scales)?)),
                None,
            ),
            (None, Some((packed, scales, codebook))) => (
                None,
                Some((
                    upload(&context, packed)?,
                    upload(&context, scales)?,
                    upload(&context, &codebook.levels())?,
                )),
            ),
            (None, None) => unreachable!("a quantized weight is int8 or 4-bit"),
        };
        Ok(Self {
            rows,
            cols,
            value: context.zeros(1)?,
            negated_grad: context.zeros(1)?,
            fused_sgd: None,
            staged: false,
            grad_dirty: false,
            moment1: context.zeros(1)?,
            moment2: context.zeros(1)?,
            moments8: None,
            momentum_only: false,
            momentum16: None,
            frozen: true,
            int8,
            four_bit,
            context,
        })
    }

    /// The int8 values and row scales of a weight made by
    /// [`DeviceParam::new_quantized`].
    pub(crate) fn int8(&self) -> Option<(&CudaSlice<i8>, &CudaSlice<f32>)> {
        self.int8.as_ref().map(|(bytes, scales)| (bytes, scales))
    }

    /// Whether the weight is held as int8 or 4-bit rather than FP32.
    pub(crate) fn is_quantized(&self) -> bool {
        self.int8.is_some() || self.four_bit.is_some()
    }

    /// The packed indices, block scales and codebook levels of a 4-bit
    /// weight made by [`DeviceParam::new_quantized`].
    pub(crate) fn four_bit(&self) -> Option<(&CudaSlice<u8>, &CudaSlice<f32>, &CudaSlice<f32>)> {
        self.four_bit
            .as_ref()
            .map(|(packed, scales, levels)| (packed, scales, levels))
    }

    /// Whether a gradient written here would be thrown away, which is what
    /// every accumulation site checks before doing its GEMM.
    pub(crate) fn is_frozen(&self) -> bool {
        self.frozen
    }

    pub(crate) fn context(&self) -> &Arc<GpuContext> {
        &self.context
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn cols(&self) -> usize {
        self.cols
    }

    /// The weight itself, for a caller that sequences its own GEMMs.
    pub(crate) fn value(&self) -> &CudaSlice<f32> {
        debug_assert!(!self.is_quantized(), "a quantized weight has no FP32 value");
        &self.value
    }

    /// The weight, for a kernel that updates it in place, such as a batch
    /// norm's running statistics.
    pub(crate) fn value_mut(&mut self) -> &mut CudaSlice<f32> {
        &mut self.value
    }

    /// `-dL/dw`, see the module documentation. A caller accumulating into this
    /// uses `alpha = -1.0`.
    pub(crate) fn negated_grad_mut(&mut self) -> &mut CudaSlice<f32> {
        &mut self.negated_grad
    }

    /// The `beta` the next writer of `negated_grad` should use, and a claim on
    /// being that writer: zero while the buffer still holds the last step's
    /// gradient, so the writer overwrites it, and one for everyone after.
    pub(crate) fn grad_beta(&mut self) -> f32 {
        f32::from(u8::from(std::mem::replace(&mut self.grad_dirty, true)))
    }

    /// Zeroes `negated_grad` for a caller that can only accumulate into it,
    /// such as a scatter of atomic adds. Does nothing once the buffer holds
    /// this step's gradient.
    pub(crate) fn clear_grad(&mut self) -> Result<(), NetworkError> {
        if std::mem::replace(&mut self.grad_dirty, true) {
            return Ok(());
        }
        self.context
            .stream
            .memset_zeros(&mut self.negated_grad)
            .map_err(cuda_err("gradient reset"))
    }

    pub(crate) fn download_value(&self, target: &mut Matrix) -> Result<(), NetworkError> {
        // The host keeps the quantized copy this was uploaded from, and a
        // frozen weight never changes on the device.
        if self.is_quantized() {
            return Ok(());
        }
        self.context.download(&self.value, target)
    }

    /// Replaces the resident weights, for a caller that computed new ones on
    /// the host — restoring a snapshot, or standing an averaged weight in.
    pub(crate) fn upload_value(&mut self, value: &Matrix) -> Result<(), NetworkError> {
        if self.is_quantized() {
            return Err(NetworkError::InvalidConfig(
                "a quantized weight holds bytes, not weights, and cannot be assigned".into(),
            ));
        }
        self.value = self.context.upload(value)?;
        Ok(())
    }

    /// The Adam moments, for a training run that persists optimizer state so a
    /// resumed run does not restart the optimizer from zero.
    ///
    /// The first moment averages the negated gradient here, so it is negated
    /// on the way out and on the way in to read the same as the host's.
    pub(crate) fn download_moments(
        &self,
        first: &mut Matrix,
        second: &mut Matrix,
    ) -> Result<(), NetworkError> {
        if self.frozen {
            return Ok(());
        }
        if self.moments8.is_none() {
            first.data.resize(first.rows * first.cols, 0.);
            second.data.resize(second.rows * second.cols, 0.);
        }
        if let Some(state) = &self.moments8 {
            let stream = &self.context.stream;
            for (index, target) in [&mut *first, &mut *second].into_iter().enumerate() {
                let codes = stream.clone_dtoh(&state.codes[index]);
                let absmax = stream.clone_dtoh(&state.absmax[index]);
                let map = stream.clone_dtoh(&state.maps[index]);
                let (codes, absmax, map) = (
                    codes.map_err(cuda_err("device to host copy"))?,
                    absmax.map_err(cuda_err("device to host copy"))?,
                    map.map_err(cuda_err("device to host copy"))?,
                );
                target.data = dequantize8(&codes, &absmax, &map);
            }
        } else if let Some(momentum) = &self.momentum16 {
            let host = self
                .context
                .stream
                .clone_dtoh(momentum)
                .map_err(cuda_err("device to host copy"))?;
            first.data = host.iter().map(|value| value.to_f32()).collect();
            second.data.fill(0.0);
        } else if self.momentum_only {
            self.context.download(&self.moment1, first)?;
            second.data.fill(0.0);
        } else {
            self.context.download(&self.moment1, first)?;
            self.context.download(&self.moment2, second)?;
        }
        first.data.iter_mut().for_each(|value| *value = -*value);
        Ok(())
    }

    /// Restores moments read back from such a file.
    pub(crate) fn upload_moments(
        &mut self,
        first: &Matrix,
        second: &Matrix,
    ) -> Result<(), NetworkError> {
        if self.frozen {
            return Ok(());
        }
        let negated: Vec<f32> = first.data.iter().map(|value| -value).collect();
        if let Some(state) = &mut self.moments8 {
            let stream = &self.context.stream;
            for (index, values) in [&negated, &second.data].into_iter().enumerate() {
                let map = stream
                    .clone_dtoh(&state.maps[index])
                    .map_err(cuda_err("device to host copy"))?;
                let (codes, absmax) = quantize8(values, &map);
                stream
                    .memcpy_htod(&codes, &mut state.codes[index])
                    .map_err(cuda_err("host to device copy"))?;
                stream
                    .memcpy_htod(&absmax, &mut state.absmax[index])
                    .map_err(cuda_err("host to device copy"))?;
            }
            return Ok(());
        }
        if let Some(momentum) = &mut self.momentum16 {
            let narrow: Vec<half::bf16> =
                negated.iter().map(|&v| half::bf16::from_f32(v)).collect();
            return self
                .context
                .stream
                .memcpy_htod(&narrow, momentum)
                .map_err(cuda_err("host to device copy"));
        }
        self.context
            .stream
            .memcpy_htod(&negated, &mut self.moment1)
            .map_err(cuda_err("host to device copy"))?;
        if self.momentum_only {
            return Ok(());
        }
        self.context
            .stream
            .memcpy_htod(&second.data, &mut self.moment2)
            .map_err(cuda_err("host to device copy"))
    }

    /// Holds the Adam moments at one byte each instead of four, or back in
    /// FP32. The moments carry over, rounded to the 8-bit grid on the way in.
    ///
    /// Each block of 256 values keeps its largest magnitude in FP32 and every
    /// value as the nearest of 256 levels of that, spaced logarithmically
    /// like bitsandbytes' dynamic map, so a block's small second moments keep
    /// their relative precision next to a large one.
    pub(crate) fn set_8bit_moments(&mut self, enabled: bool) -> Result<(), NetworkError> {
        self.configure_8bit(enabled, false)
    }
    pub(crate) fn configure_8bit(
        &mut self,
        enabled: bool,
        fresh: bool,
    ) -> Result<(), NetworkError> {
        if self.frozen
            || self.is_quantized()
            || self.momentum_only
            || enabled == self.moments8.is_some()
        {
            return Ok(());
        }
        let len = self.rows * self.cols;
        let saved = if fresh {
            None
        } else {
            let mut first = Matrix::new(self.rows, self.cols);
            let mut second = Matrix::new(self.rows, self.cols);
            self.download_moments(&mut first, &mut second)?;
            Some((first, second))
        };
        let (moments, state) = match enabled {
            true => {
                let stream = &self.context.stream;
                let blocks = len.div_ceil(STATE_BLOCK);
                let bytes = |len| {
                    stream
                        .alloc_zeros::<u8>(len)
                        .map_err(cuda_alloc_err("device allocation", len))
                };
                let maps = [dynamic_map(true), dynamic_map(false)];
                let state = Moments8 {
                    codes: [bytes(len)?, bytes(len)?],
                    absmax: [self.context.zeros(blocks)?, self.context.zeros(blocks)?],
                    maps: [
                        stream
                            .clone_htod(&maps[0])
                            .map_err(cuda_err("host to device copy"))?,
                        stream
                            .clone_htod(&maps[1])
                            .map_err(cuda_err("host to device copy"))?,
                    ],
                };
                (1, Some(state))
            }
            false => (len, None),
        };
        self.moment1 = self.context.zeros(moments)?;
        self.moment2 = self.context.zeros(moments)?;
        self.moments8 = state;
        if let Some((first, second)) = saved {
            self.upload_moments(&first, &second)?;
        }
        Ok(())
    }

    /// Holds the Muon momentum alone, in FP32: `moment2` and any 8-bit state
    /// are released, and the first moment carries over as the momentum. For
    /// the weights [`Optimizer::Muon`] orthogonalizes; an Adam step on such a
    /// weight is refused afterwards.
    pub(crate) fn set_momentum_only(&mut self) -> Result<(), NetworkError> {
        if self.frozen || self.is_quantized() || self.momentum_only {
            return Ok(());
        }
        let mut first = Matrix::new(self.rows, self.cols);
        let mut second = Matrix::new(self.rows, self.cols);
        self.download_moments(&mut first, &mut second)?;
        self.moments8 = None;
        self.moment1 = self.context.zeros(self.rows * self.cols)?;
        self.moment2 = self.context.zeros(1)?;
        self.momentum_only = true;
        self.upload_moments(&first, &second)
    }

    /// Holds the Muon momentum as BF16 (two bytes a weight) instead of FP32,
    /// or back in FP32. The momentum carries over, rounded on the way in. Only
    /// for a weight [`DeviceParam::set_momentum_only`] already converted.
    pub(crate) fn set_bf16_momentum(&mut self, enabled: bool) -> Result<(), NetworkError> {
        if !self.momentum_only || enabled == self.momentum16.is_some() {
            return Ok(());
        }
        let n = self.rows * self.cols;
        let mut first = Matrix::new(self.rows, self.cols);
        let mut second = Matrix::new(self.rows, self.cols);
        self.download_moments(&mut first, &mut second)?;
        match enabled {
            true => {
                self.moment1 = self.context.zeros(1)?;
                self.momentum16 = Some(
                    self.context
                        .stream
                        .alloc_zeros::<half::bf16>(n)
                        .map_err(cuda_alloc_err("device allocation", 2 * n))?,
                );
            }
            false => {
                self.momentum16 = None;
                self.moment1 = self.context.zeros(n)?;
            }
        }
        self.upload_moments(&first, &second)
    }

    /// Bytes the device holds for the momentum, or the first Adam moment.
    #[cfg(test)]
    pub(crate) fn momentum_bytes(&self) -> usize {
        match &self.momentum16 {
            Some(momentum) => 2 * momentum.len(),
            None => 4 * self.moment1.len(),
        }
    }

    /// One Muon step on the device, all of it on the device apart from the
    /// norm: momentum, Nesterov, Newton-Schulz as FP32 cuBLAS GEMMs (TF32 when
    /// the context runs mixed precision), and the scaled update. The gradient
    /// and momentum are negated here, which Newton-Schulz, an odd polynomial,
    /// carries through to a negated `X`.
    ///
    /// Allocates its work buffers every step and reads the norm back
    /// to the host (one sync per hidden matrix); pool them and keep the norm on
    /// the device if 6.5 shows the overhead matters.
    fn muon_step(
        &mut self,
        learning_rate: f32,
        momentum: f32,
        nesterov: bool,
        ns_steps: usize,
        weight_decay: f32,
    ) -> Result<(), NetworkError> {
        let context = self.context.clone();
        let stream = &context.stream;
        let (rows, cols) = (self.rows, self.cols);
        let n = rows * cols;
        // BF16 momentum is widened into an FP32 buffer for the update and
        // narrowed back before Newton-Schulz, which then runs without it.
        let placeholder = match &self.momentum16 {
            Some(narrow) => {
                let mut wide = context.zeros(n)?;
                unsafe {
                    stream
                        .launch_builder(&context.model.from_bf16)
                        .arg(&mut wide)
                        .arg(narrow)
                        .arg(&(n as i32))
                        .launch(cfg(n))
                        .map_err(cuda_err("BF16 widening kernel"))?;
                }
                Some(std::mem::replace(&mut self.moment1, wide))
            }
            None => None,
        };
        // B <- mu B + G
        scale_device(&context, &mut self.moment1, n, momentum)?;
        axpy_device(&context, &mut self.moment1, &self.negated_grad, n, 1.0)?;
        // G + mu B, or B
        let mut x = match nesterov {
            true => {
                let mut x = stream
                    .clone_dtod(&self.negated_grad)
                    .map_err(cuda_err("device to device copy"))?;
                axpy_device(&context, &mut x, &self.moment1, n, momentum)?;
                x
            }
            false => stream
                .clone_dtod(&self.moment1)
                .map_err(cuda_err("device to device copy"))?,
        };
        if let (Some(placeholder), Some(narrow)) = (placeholder, &mut self.momentum16) {
            unsafe {
                stream
                    .launch_builder(&context.model.to_bf16)
                    .arg(narrow)
                    .arg(&self.moment1)
                    .arg(&(n as i32))
                    .launch(cfg(n))
                    .map_err(cuda_err("BF16 cast kernel"))?;
            }
            self.moment1 = placeholder;
        }
        let norm = nrm2_device(&context, &x, n)?;
        scale_device(&context, &mut x, n, 1.0 / (norm + 1e-7))?;

        // The row-major `rows x cols` buffer is the column-major `cols x rows`
        // matrix Z = X^T. Wide X (rows <= cols): A = X X^T = Z^T Z and
        // X <- a X + B X is Z <- a Z + Z B (B is symmetric). Tall X works on
        // X^T = Z directly: A = Z Z^T, Z <- a Z + B Z. No transposes either way.
        let wide = rows <= cols;
        let g = rows.min(cols);
        let (a, b, c) = crate::muon::NS_COEFFICIENTS;
        let mut gram = context.zeros(g * g)?;
        let mut poly = context.zeros(g * g)?;
        let mut next = context.zeros(n)?;
        let gemm = |transa, transb, m, n, k, alpha, lda, ldb, beta, ldc| GemmConfig {
            transa,
            transb,
            m: m as i32,
            n: n as i32,
            k: k as i32,
            alpha,
            lda: lda as i32,
            ldb: ldb as i32,
            beta,
            ldc: ldc as i32,
        };
        let (op_n, op_t) = (
            cublasOperation_t::CUBLAS_OP_N,
            cublasOperation_t::CUBLAS_OP_T,
        );
        for _ in 0..ns_steps {
            let gram_config = match wide {
                true => gemm(op_t, op_n, g, g, cols, 1.0, cols, cols, 0.0, g),
                false => gemm(op_n, op_t, g, g, rows, 1.0, cols, cols, 0.0, g),
            };
            unsafe { context.blas.gemm(gram_config, &x, &x, &mut gram) }
                .map_err(cuda_err("cuBLAS GEMM"))?;
            // poly = b A + c A A
            stream
                .memcpy_dtod(&gram, &mut poly)
                .map_err(cuda_err("device to device copy"))?;
            unsafe {
                context.blas.gemm(
                    gemm(op_n, op_n, g, g, g, c, g, g, b, g),
                    &gram,
                    &gram,
                    &mut poly,
                )
            }
            .map_err(cuda_err("cuBLAS GEMM"))?;
            // next = a Z + (Z poly | poly Z)
            stream
                .memcpy_dtod(&x, &mut next)
                .map_err(cuda_err("device to device copy"))?;
            let result = match wide {
                true => unsafe {
                    context.blas.gemm(
                        gemm(op_n, op_n, cols, rows, rows, 1.0, cols, rows, a, cols),
                        &x,
                        &poly,
                        &mut next,
                    )
                },
                false => unsafe {
                    context.blas.gemm(
                        gemm(op_n, op_n, cols, rows, cols, 1.0, cols, cols, a, cols),
                        &poly,
                        &x,
                        &mut next,
                    )
                },
            };
            result.map_err(cuda_err("cuBLAS GEMM"))?;
            std::mem::swap(&mut x, &mut next);
        }

        // W <- W - lr (0.2 sqrt(max) X + wd W), with x holding -X.
        scale_device(
            &context,
            &mut self.value,
            n,
            1.0 - learning_rate * weight_decay,
        )?;
        let shape_scale = 0.2 * (rows.max(cols) as f32).sqrt();
        axpy_device(
            &context,
            &mut self.value,
            &x,
            n,
            learning_rate * shape_scale,
        )
    }

    /// The L2 norm of this parameter's gradient, computed on the device.
    ///
    /// The sign convention does not matter to a norm, so the negated buffer is
    /// read as it stands. A parameter that took no gradient this step reports
    /// zero rather than the stale buffer `grad_dirty` is guarding.
    pub(crate) fn grad_norm(&self) -> Result<f32, NetworkError> {
        if self.frozen || !self.grad_dirty {
            return Ok(0.0);
        }
        let (pointer, _guard) = self.negated_grad.device_ptr(&self.context.stream);
        let mut norm = 0.0f32;
        // cuBLAS scales internally, so a gradient that would overflow the
        // square of an f32 still gets a finite norm. Pointer mode is the
        // default host one, which makes this call synchronizing.
        let status = unsafe {
            cublas_sys::cublasSnrm2_v2(
                *self.context.blas.handle(),
                (self.rows * self.cols) as i32,
                pointer as *const f32,
                1,
                &mut norm,
            )
        };
        if status != cublas_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return Err(NetworkError::Cuda(format!(
                "cuBLAS gradient norm failed: {status:?}"
            )));
        }
        Ok(norm)
    }

    /// The plain `dL/dw`, negating the device convention on the way out.
    pub(crate) fn download_grad(&self, target: &mut Matrix) -> Result<(), NetworkError> {
        if !self.frozen {
            target.data.resize(target.rows * target.cols, 0.);
        }
        if self.frozen || !self.grad_dirty {
            target.zeros();
            return Ok(());
        }
        self.context.download(&self.negated_grad, target)?;
        for slot in &mut target.data {
            *slot = -*slot;
        }
        Ok(())
    }

    pub(crate) fn stage_sgd(
        &mut self,
        grad: &CudaView<'_, u8>,
        stride: usize,
        input: &CudaView<'_, u8>,
        rows: usize,
    ) -> Result<bool, NetworkError> {
        let Some(lr) = self.fused_sgd else {
            return Ok(false);
        };
        if self.grad_dirty || self.frozen {
            return Ok(false);
        }
        if stride < self.rows
            || rows == 0
            || grad.len() / 2 < (rows - 1) * stride + self.rows
            || input.len() / 2 < rows * self.cols
        {
            return Err(NetworkError::Cuda(
                "invalid SGD projection dimensions".into(),
            ));
        }
        if self.staged {
            act_lhs_transposed(
                &self.context,
                grad,
                stride,
                input,
                self.cols,
                true,
                false,
                &mut self.negated_grad,
                self.cols,
                rows,
                self.rows,
                self.cols,
                -lr,
                1.0,
            )?;
            return Ok(true);
        }
        let g = GemmConfig {
            transa: cublasOperation_t::CUBLAS_OP_N,
            transb: cublasOperation_t::CUBLAS_OP_T,
            m: self.cols as i32,
            n: self.rows as i32,
            k: rows as i32,
            alpha: -lr,
            lda: self.cols as i32,
            ldb: stride as i32,
            beta: 1.,
            ldc: self.cols as i32,
        };
        let stream = &self.context.stream;
        let (a, _a) = input.device_ptr(stream);
        let (b, _b) = grad.device_ptr(stream);
        let (c, _c) = self.value.device_ptr(stream);
        let (d, _d) = self.negated_grad.device_ptr_mut(stream);
        // The narrow input spans were checked above. C and D are independent
        // FP32 allocations owned by this trainable parameter on this stream.
        self.staged = unsafe { autotune::run(&self.context, &g, a, b, c, d, false)? };
        if !self.staged {
            self.fused_sgd = None;
        }
        Ok(self.staged)
    }

    pub(crate) fn zero_grad(&mut self) {
        self.fused_sgd = None;
        self.staged = false;
        self.grad_dirty = false;
    }

    /// `output[tokens, rows] = input[tokens, cols] . value^T`.
    pub(crate) fn matmul_rhs_transposed(&self, input: &Matrix) -> Matrix {
        let mut output = Matrix::new(input.rows, self.rows);
        let result = (|| {
            let device_input = self.context.upload(input)?;
            let mut device_output = self.context.zeros(output.data.len())?;
            gemm_rhs_transposed(
                &self.context,
                &device_input,
                self.cols,
                &self.value,
                self.cols,
                &mut device_output,
                self.rows,
                input.rows,
                self.rows,
                self.cols,
                1.0,
                0.0,
            )?;
            self.context.download(&device_output, &mut output)
        })();
        self.context.guard(result, ());
        output
    }

    /// [`DeviceParam::matmul_rhs_transposed`] for an operand that is already on
    /// the device and a result that stays there.
    ///
    /// `input[rows, cols] . value^T -> [rows, self.rows]`.
    pub(crate) fn matmul_rhs_transposed_device(
        &self,
        input: &CudaSlice<f32>,
        rows: usize,
    ) -> Result<CudaSlice<f32>, NetworkError> {
        let mut output = self.context.uninit(rows * self.rows)?;
        gemm_rhs_transposed(
            &self.context,
            input,
            self.cols,
            &self.value,
            self.cols,
            &mut output,
            self.rows,
            rows,
            self.rows,
            self.cols,
            1.0,
            0.0,
        )?;
        Ok(output)
    }

    /// [`DeviceParam::matmul_rhs_transposed_device`] over bf16 operands:
    /// `input` and `weight` from [`GpuContext::im2col_bf16`] and
    /// [`GpuContext::bf16_bytes`], accumulated in FP32.
    pub(crate) fn matmul_rhs_transposed_bf16(
        &self,
        input: &CudaSlice<u8>,
        weight: &CudaSlice<u8>,
        rows: usize,
    ) -> Result<CudaSlice<f32>, NetworkError> {
        let mut output = self.context.uninit(rows * self.rows)?;
        act_rhs_transposed(
            &self.context,
            &input.slice(..),
            self.cols,
            &weight.slice(..),
            self.cols,
            true,
            false,
            &mut output,
            self.rows,
            rows,
            self.rows,
            self.cols,
            1.0,
            0.0,
        )?;
        Ok(output)
    }

    /// [`DeviceParam::matmul`] for a device-resident operand and result.
    ///
    /// `input[rows, self.rows] . value -> [rows, cols]`.
    pub(crate) fn matmul_device(
        &self,
        input: &CudaSlice<f32>,
        rows: usize,
    ) -> Result<CudaSlice<f32>, NetworkError> {
        // Beta 0: the GEMM writes every element without reading it.
        let mut output = self.context.uninit(rows * self.cols)?;
        gemm_plain(
            &self.context,
            input,
            self.rows,
            &self.value,
            self.cols,
            &mut output,
            self.cols,
            rows,
            self.cols,
            self.rows,
            1.0,
            0.0,
        )?;
        Ok(output)
    }

    /// `input[rows, self.rows] . value -> [rows, cols]` over bf16 operands,
    /// `weight` from [`GpuContext::bf16_bytes`], with a bf16 result.
    pub(crate) fn matmul_bf16(
        &self,
        input: &CudaSlice<u8>,
        weight: &CudaSlice<u8>,
        rows: usize,
    ) -> Result<CudaSlice<u8>, NetworkError> {
        let mut output = self.context.uninit_bytes(2 * rows * self.cols)?;
        act_plain(
            &self.context,
            &input.slice(..),
            self.rows,
            &weight.slice(..),
            self.cols,
            true,
            true,
            &mut output,
            self.cols,
            rows,
            self.cols,
            self.rows,
            1.0,
            0.0,
        )?;
        Ok(output)
    }

    /// [`DeviceParam::accumulate_grad_device`] over bf16 operands, accumulated
    /// in FP32.
    pub(crate) fn accumulate_grad_bf16(
        &mut self,
        grad_output: &CudaSlice<u8>,
        input: &CudaSlice<u8>,
        rows: usize,
    ) -> Result<(), NetworkError> {
        if self.frozen {
            return Ok(());
        }
        let beta = self.grad_beta();
        act_lhs_transposed(
            &self.context,
            &grad_output.slice(..),
            self.rows,
            &input.slice(..),
            self.cols,
            true,
            false,
            &mut self.negated_grad,
            self.cols,
            rows,
            self.rows,
            self.cols,
            -1.0,
            beta,
        )
    }

    /// [`DeviceParam::accumulate_grad`] for operands that are already resident.
    pub(crate) fn accumulate_grad_device(
        &mut self,
        grad_output: &CudaSlice<f32>,
        input: &CudaSlice<f32>,
        rows: usize,
    ) -> Result<(), NetworkError> {
        if self.frozen {
            return Ok(());
        }
        let beta = self.grad_beta();
        gemm_lhs_transposed(
            &self.context,
            grad_output,
            self.rows,
            input,
            self.cols,
            &mut self.negated_grad,
            self.cols,
            rows,
            self.rows,
            self.cols,
            -1.0,
            beta,
        )
    }

    /// `output[tokens, cols] = input[tokens, rows] . value`.
    pub(crate) fn matmul(&self, input: &Matrix) -> Matrix {
        let mut output = Matrix::new(input.rows, self.cols);
        let result = (|| {
            let device_input = self.context.upload(input)?;
            let mut device_output = self.context.zeros(output.data.len())?;
            gemm_plain(
                &self.context,
                &device_input,
                self.rows,
                &self.value,
                self.cols,
                &mut device_output,
                self.cols,
                input.rows,
                self.cols,
                self.rows,
                1.0,
                0.0,
            )?;
            self.context.download(&device_output, &mut output)
        })();
        self.context.guard(result, ());
        output
    }

    /// `negated_grad -= grad_output[tokens, rows]^T . input[tokens, cols]`.
    pub(crate) fn accumulate_grad(&mut self, grad_output: &Matrix, input: &Matrix) {
        if self.frozen {
            return;
        }
        let result = (|| {
            let device_grad_output = self.context.upload(grad_output)?;
            let device_input = self.context.upload(input)?;
            let beta = self.grad_beta();
            gemm_lhs_transposed(
                &self.context,
                &device_grad_output,
                self.rows,
                &device_input,
                self.cols,
                &mut self.negated_grad,
                self.cols,
                grad_output.rows,
                self.rows,
                self.cols,
                -1.0,
                beta,
            )
        })();
        self.context.guard(result, ());
    }

    /// `output[ids.len(), cols] = value[ids, ..]`, the embedding gather.
    pub(crate) fn gather(&self, ids: &[u32]) -> Matrix {
        let mut output = Matrix::new(ids.len(), self.cols);
        let result = (|| {
            let device_ids = self
                .context
                .stream
                .clone_htod(&ids.to_vec())
                .map_err(cuda_err("host to device copy"))?;
            let mut device_output = self.context.zeros(output.data.len())?;
            let elements = ids.len() * self.cols;
            unsafe {
                self.context
                    .stream
                    .launch_builder(&self.context.gather)
                    .arg(&mut device_output)
                    .arg(&self.value)
                    .arg(&device_ids)
                    .arg(&0i32)
                    .arg(&(ids.len() as i32))
                    .arg(&(self.cols as i32))
                    .launch(cfg(elements))
                    .map_err(cuda_err("embedding gather kernel"))?;
            }
            self.context.download(&device_output, &mut output)
        })();
        self.context.guard(result, ());
        output
    }

    /// Scatter-add of the gather's gradient, one row per token id.
    pub(crate) fn scatter_grad(&mut self, ids: &[u32], grad_output: &Matrix) {
        if self.frozen {
            return;
        }
        let result = (|| -> Result<(), NetworkError> {
            let device_ids = self
                .context
                .stream
                .clone_htod(&ids.to_vec())
                .map_err(cuda_err("host to device copy"))?;
            let device_grad = self.context.upload(grad_output)?;
            self.clear_grad()?;
            let elements = ids.len() * self.cols;
            unsafe {
                self.context
                    .stream
                    .launch_builder(&self.context.scatter)
                    .arg(&mut self.negated_grad)
                    .arg(&device_grad)
                    .arg(&device_ids)
                    .arg(&(ids.len() as i32))
                    .arg(&(self.cols as i32))
                    .launch(cfg(elements))
                    .map_err(cuda_err("embedding scatter kernel"))?;
            }
            Ok(())
        })();
        self.context.guard(result, ());
    }

    /// One optimizer step on the device, reusing `cuda_training`'s kernels.
    pub(crate) fn step(&mut self, optimizer: &Optimizer, step: usize, scale: f32) {
        if self.frozen {
            return;
        }
        self.fused_sgd = None;
        if std::mem::take(&mut self.staged) {
            std::mem::swap(&mut self.value, &mut self.negated_grad);
            self.grad_dirty = false;
            return;
        }
        let elements = self.rows * self.cols;
        let result = (|| -> Result<(), NetworkError> {
            // A parameter that took no gradient this step still takes a step,
            // on its moments alone, so the stale buffer has to become zeros.
            self.clear_grad()?;
            if scale != 1.0 {
                unsafe {
                    self.context
                        .stream
                        .launch_builder(&self.context.scale)
                        .arg(&mut self.negated_grad)
                        .arg(&(elements as i32))
                        .arg(&scale)
                        .launch(cfg(elements))
                        .map_err(cuda_err("gradient scaling kernel"))?;
                }
            }
            match *optimizer {
                Optimizer::Sgd { learning_rate } => unsafe {
                    self.context
                        .stream
                        .launch_builder(&self.context.sgd)
                        .arg(&mut self.value)
                        .arg(&self.negated_grad)
                        .arg(&(elements as i32))
                        .arg(&learning_rate)
                        .launch(cfg(elements))
                        .map_err(cuda_err("SGD update kernel"))?;
                },
                Optimizer::Adam { .. } if self.momentum_only => {
                    return Err(NetworkError::UnsupportedCuda(
                        "an Adam step on a weight that holds Muon momentum alone".into(),
                    ));
                }
                Optimizer::Adam {
                    learning_rate,
                    beta1,
                    beta2,
                    epsilon,
                    weight_decay,
                } => {
                    let correction1 = 1.0 - beta1.powi(step as i32);
                    let correction2 = 1.0 - beta2.powi(step as i32);
                    if let Some(state) = &mut self.moments8 {
                        let [codes1, codes2] = &mut state.codes;
                        let [absmax1, absmax2] = &mut state.absmax;
                        unsafe {
                            self.context
                                .stream
                                .launch_builder(&self.context.adam8)
                                .arg(&mut self.value)
                                .arg(&self.negated_grad)
                                .arg(codes1)
                                .arg(codes2)
                                .arg(absmax1)
                                .arg(absmax2)
                                .arg(&state.maps[0])
                                .arg(&state.maps[1])
                                .arg(&(elements as i32))
                                .arg(&learning_rate)
                                .arg(&beta1)
                                .arg(&beta2)
                                .arg(&epsilon)
                                .arg(&correction1)
                                .arg(&correction2)
                                .arg(&weight_decay)
                                .launch(LaunchConfig {
                                    grid_dim: (elements.div_ceil(STATE_BLOCK) as u32, 1, 1),
                                    block_dim: (STATE_BLOCK as u32, 1, 1),
                                    shared_mem_bytes: 0,
                                })
                                .map_err(cuda_err("8-bit Adam update kernel"))?;
                        }
                        self.grad_dirty = false;
                        return Ok(());
                    }
                    unsafe {
                        self.context
                            .stream
                            .launch_builder(&self.context.adam)
                            .arg(&mut self.value)
                            .arg(&self.negated_grad)
                            .arg(&mut self.moment1)
                            .arg(&mut self.moment2)
                            .arg(&(elements as i32))
                            .arg(&learning_rate)
                            .arg(&beta1)
                            .arg(&beta2)
                            .arg(&epsilon)
                            .arg(&correction1)
                            .arg(&correction2)
                            .arg(&weight_decay)
                            .launch(cfg(elements))
                            .map_err(cuda_err("Adam update kernel"))?;
                    }
                }
                // Like Adam's here, the moment averages the negated gradient.
                Optimizer::Lion { .. } if self.moments8.is_some() => {
                    return Err(NetworkError::UnsupportedCuda(
                        "8-bit optimizer state is for Adam; Lion keeps FP32 moments".into(),
                    ));
                }
                Optimizer::Lion {
                    learning_rate,
                    beta1,
                    beta2,
                    weight_decay,
                } => unsafe {
                    self.context
                        .stream
                        .launch_builder(&self.context.lion)
                        .arg(&mut self.value)
                        .arg(&self.negated_grad)
                        .arg(&mut self.moment1)
                        .arg(&(elements as i32))
                        .arg(&learning_rate)
                        .arg(&beta1)
                        .arg(&beta2)
                        .arg(&weight_decay)
                        .launch(cfg(elements))
                        .map_err(cuda_err("Lion update kernel"))?;
                },
                Optimizer::Muon { .. } if self.moments8.is_some() => {
                    return Err(NetworkError::UnsupportedCuda(
                        "8-bit optimizer state is for the AdamW group; Muon keeps FP32 momentum"
                            .into(),
                    ));
                }
                Optimizer::Muon {
                    learning_rate,
                    momentum,
                    nesterov,
                    ns_steps,
                    weight_decay,
                    ..
                } => self.muon_step(learning_rate, momentum, nesterov, ns_steps, weight_decay)?,
            }
            self.grad_dirty = false;
            Ok(())
        })();
        self.context.guard(result, ());
    }
}

/// `x *= s` over the first `n` values.
pub(crate) fn scale_device(
    context: &GpuContext,
    x: &mut CudaSlice<f32>,
    n: usize,
    s: f32,
) -> Result<(), NetworkError> {
    unsafe {
        context
            .stream
            .launch_builder(&context.scale)
            .arg(x)
            .arg(&(n as i32))
            .arg(&s)
            .launch(cfg(n))
            .map_err(cuda_err("scaling kernel"))?;
    }
    Ok(())
}

/// `x += alpha * y`, through the SGD kernel.
fn axpy_device(
    context: &GpuContext,
    x: &mut CudaSlice<f32>,
    y: &CudaSlice<f32>,
    n: usize,
    alpha: f32,
) -> Result<(), NetworkError> {
    unsafe {
        context
            .stream
            .launch_builder(&context.sgd)
            .arg(x)
            .arg(y)
            .arg(&(n as i32))
            .arg(&alpha)
            .launch(cfg(n))
            .map_err(cuda_err("axpy kernel"))?;
    }
    Ok(())
}

/// The L2 norm of the first `n` values. Synchronizing: host pointer mode.
fn nrm2_device(context: &GpuContext, x: &CudaSlice<f32>, n: usize) -> Result<f32, NetworkError> {
    let (pointer, _guard) = x.device_ptr(&context.stream);
    let mut norm = 0.0f32;
    let status = unsafe {
        cublas_sys::cublasSnrm2_v2(
            *context.blas.handle(),
            n as i32,
            pointer as *const f32,
            1,
            &mut norm,
        )
    };
    if status != cublas_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        return Err(NetworkError::Cuda(format!(
            "cuBLAS norm failed: {status:?}"
        )));
    }
    Ok(norm)
}

/// Attention entry point used by [`MultiHeadAttention`](crate::attention::MultiHeadAttention).
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_heads(
    context: &Arc<GpuContext>,
    queries: &Matrix,
    keys: &Matrix,
    values: &Matrix,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    position_offset: usize,
    keep_probabilities: bool,
) -> (Vec<Matrix>, Matrix) {
    let fallback = (Vec::new(), Matrix::new(queries.rows, num_heads * head_dim));
    let result = context.attention(
        queries,
        keys,
        values,
        num_heads,
        num_kv_heads,
        head_dim,
        position_offset,
        keep_probabilities,
    );
    context.guard(result, fallback)
}

// The three GEMM shapes below are the row-major forms already proven by
// `cuda_training::{gemm, propagate_delta, grad_weights}`, generalized with
// explicit leading dimensions (so a head can be a strided view of a packed
// [tokens, heads * head_dim] buffer) and with alpha/beta exposed (so gradients
// accumulate in place and scores carry the 1/sqrt(head_dim) scale for free).
// cuBLAS is column-major, so a row-major `[r, c]` buffer with row stride `ld`
// is read as a column-major `[c, r]` with leading dimension `ld`.

/// Runs one GEMM, in BF16 when the context asks for reduced precision.
///
/// With reduced precision off, or for a caller whose operands are already
/// BF16 (the language-model head), this is exactly `blas.gemm`. Otherwise the
/// same operands go to `cublasGemmEx` with a `32F_FAST_16BF` compute type: A,
/// B and C stay FP32 in memory and cuBLAS still accumulates in FP32, and the
/// only change is that the multiplier inputs are rounded to BF16 inside the
/// tensor cores. Ampere runs BF16 tensor operations at twice the TF32 rate,
/// and on the default mixture-of-experts preset the transformer-block GEMMs
/// are more than half of all device time, so this is where the flag pays.
///
/// # Safety
///
/// Same contract as `Gemm::gemm`: the configuration must describe the three
/// buffers correctly.
unsafe fn gemm_dispatch<T: 'static, A: DevicePtr<T>, B: DevicePtr<T>, C: DevicePtrMut<T>>(
    context: &GpuContext,
    config: GemmConfig<T>,
    a: &A,
    b: &B,
    c: &mut C,
) -> Result<(), NetworkError>
where
    CudaBlas: Gemm<T>,
{
    trace_gemm(|| {
        format!(
            "generic,{},{},false,{:?},{:?},{},{},{}",
            std::any::type_name::<T>(),
            if context.mixed_precision && TypeId::of::<T>() == TypeId::of::<f32>() {
                "CUBLAS_COMPUTE_32F_FAST_16BF"
            } else {
                "native"
            },
            config.transa,
            config.transb,
            config.m,
            config.n,
            config.k
        )
    });
    if let Some(beta) = (&config.beta as &dyn std::any::Any).downcast_ref::<f32>() {
        fp8_profile::product(
            if context.mixed_precision {
                "bf16_cast"
            } else {
                "fp32"
            },
            [config.m, config.n, config.k].map(|x| x as usize),
            1,
            4,
            4,
            *beta != 0.0,
        );
    }
    if !context.mixed_precision || TypeId::of::<T>() != TypeId::of::<f32>() {
        return unsafe { context.blas.gemm(config, a, b, c) }.map_err(cuda_err("cuBLAS GEMM"));
    }
    let (a_pointer, _a_guard) = a.device_ptr(&context.stream);
    let (b_pointer, _b_guard) = b.device_ptr(&context.stream);
    let (c_pointer, _c_guard) = c.device_ptr_mut(&context.stream);
    unsafe {
        cublas::gemm_ex(
            *context.blas.handle(),
            config.transa,
            config.transb,
            config.m,
            config.n,
            config.k,
            &config.alpha as *const T as *const std::ffi::c_void,
            a_pointer as *const std::ffi::c_void,
            cublas_sys::cudaDataType_t::CUDA_R_32F,
            config.lda,
            b_pointer as *const std::ffi::c_void,
            cublas_sys::cudaDataType_t::CUDA_R_32F,
            config.ldb,
            &config.beta as *const T as *const std::ffi::c_void,
            c_pointer as *mut std::ffi::c_void,
            cublas_sys::cudaDataType_t::CUDA_R_32F,
            config.ldc,
            cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_16BF,
            cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        )
    }
    .map_err(cuda_err("cuBLAS BF16 GEMM"))
}

/// One GEMM whose operands are untyped bytes, either narrow or FP32.
///
/// [`Act`](crate::gpu_model::Act) stores the block activations narrow whenever
/// reduced precision is on, because every one of them is read only by a GEMM
/// that would have rounded it to BF16 inside the tensor cores anyway. Handing
/// cuBLAS BF16 operands instead of FP32 ones with a `32F_FAST_16BF` compute
/// type changes which kernel it picks: `s16816 ... align8`, twice the k per
/// instruction, rather than `s1688 ... align4`. The accumulator stays FP32
/// either way, so this is the same arithmetic on a better kernel.
///
/// A context built by [`GpuContext::half_accumulate`] reads those same narrow
/// bytes as FP16 and accumulates in FP16 too, which is the one case where the
/// arithmetic does change. See that function for why.
///
/// # Safety
///
/// Same contract as `Gemm::gemm`: the configuration must describe the three
/// buffers correctly, and `narrow` must say how the operand bytes are laid out.
unsafe fn act_dispatch<T, C: DevicePtrMut<T>>(
    context: &GpuContext,
    config: GemmConfig<f32>,
    a: &CudaView<'_, u8>,
    b: &CudaView<'_, u8>,
    narrow: bool,
    out_narrow: bool,
    c: &mut C,
) -> Result<(), NetworkError> {
    if narrow && !context.half_accumulate && spark_fp8::run(context, &config, a, b, c, out_narrow)?
    {
        return Ok(());
    }
    let _timer = if narrow && !out_narrow && !context.half_accumulate {
        fp8_profile::fallback(&context.stream, &config)
    } else {
        None
    };
    // Wide operands keep the `32F_FAST_16BF` compute type `gemm_dispatch`
    // uses, so a buffer that stayed FP32 (the routed feed-forward's, whose
    // gathers and scatters are FP32 kernels) runs on exactly the kernel it ran
    // on before.
    let (operand, compute) = if narrow && context.half_accumulate {
        (
            cublas_sys::cudaDataType_t::CUDA_R_16F,
            cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_16F,
        )
    } else if narrow {
        (
            cublas_sys::cudaDataType_t::CUDA_R_16BF,
            cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
        )
    } else if context.mixed_precision {
        (
            cublas_sys::cudaDataType_t::CUDA_R_32F,
            cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_16BF,
        )
    } else {
        (
            cublas_sys::cudaDataType_t::CUDA_R_32F,
            cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
        )
    };
    // cuBLAS reads the two scalars at the compute type's width, so an FP16
    // accumulator wants them as halves and anything else as floats.
    trace_gemm(|| {
        format!(
            "activation,{operand:?},{compute:?},{out_narrow},{:?},{:?},{},{},{}",
            config.transa, config.transb, config.m, config.n, config.k
        )
    });
    let half = compute == cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_16F;
    let kind = if half {
        "fp16"
    } else if narrow {
        "bf16"
    } else if context.mixed_precision {
        "bf16_cast"
    } else {
        "fp32"
    };
    fp8_profile::product(
        kind,
        [config.m, config.n, config.k].map(|x| x as usize),
        1,
        if narrow { 2 } else { 4 },
        if out_narrow { 2 } else { 4 },
        config.beta != 0.0,
    );
    let scalars = (
        half::f16::from_f32(config.alpha),
        half::f16::from_f32(config.beta),
    );
    let (alpha, beta): (*const std::ffi::c_void, *const std::ffi::c_void) = match half {
        true => (
            &scalars.0 as *const half::f16 as *const _,
            &scalars.1 as *const half::f16 as *const _,
        ),
        false => (
            &config.alpha as *const f32 as *const _,
            &config.beta as *const f32 as *const _,
        ),
    };
    let (a_pointer, _a_guard) = a.device_ptr(&context.stream);
    let (b_pointer, _b_guard) = b.device_ptr(&context.stream);
    let (c_pointer, _c_guard) = c.device_ptr_mut(&context.stream);
    unsafe {
        if narrow
            && !half
            && autotune::run(
                context, &config, a_pointer, b_pointer, c_pointer, c_pointer, out_narrow,
            )?
        {
            return Ok(());
        }
        cublas::gemm_ex(
            *context.blas.handle(),
            config.transa,
            config.transb,
            config.m,
            config.n,
            config.k,
            alpha,
            a_pointer as *const std::ffi::c_void,
            operand,
            config.lda,
            b_pointer as *const std::ffi::c_void,
            operand,
            config.ldb,
            beta,
            c_pointer as *mut std::ffi::c_void,
            match (out_narrow, half) {
                (true, true) => cublas_sys::cudaDataType_t::CUDA_R_16F,
                (true, false) => cublas_sys::cudaDataType_t::CUDA_R_16BF,
                (false, _) => cublas_sys::cudaDataType_t::CUDA_R_32F,
            },
            config.ldc,
            compute,
            // The tensor-op hint is what makes cuBLAS prefer a tensor-core
            // kernel for operands it might otherwise run on the FP32 units.
            // An FP16 accumulator has no such kernels to fall back to, and
            // the hint measured slower there, so it is left off.
            match half {
                true => cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                false => cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            },
        )
    }
    .map_err(cuda_err("cuBLAS narrow GEMM"))
}

/// [`gemm_rhs_transposed`] over [`act_dispatch`] operands.
///
/// `out_narrow` narrows the result too, which saves the separate cast kernel
/// when the only reader of the result is a kernel that takes narrow input.
#[allow(clippy::too_many_arguments)]
pub(crate) fn act_rhs_transposed<T, O: DevicePtrMut<T>>(
    context: &GpuContext,
    x: &CudaView<'_, u8>,
    x_stride: usize,
    w: &CudaView<'_, u8>,
    w_stride: usize,
    narrow: bool,
    out_narrow: bool,
    out: &mut O,
    out_stride: usize,
    rows: usize,
    units: usize,
    inner: usize,
    alpha: f32,
    beta: f32,
) -> Result<(), NetworkError> {
    let config = GemmConfig {
        transa: cublasOperation_t::CUBLAS_OP_T,
        transb: cublasOperation_t::CUBLAS_OP_N,
        m: units as i32,
        n: rows as i32,
        k: inner as i32,
        alpha,
        lda: w_stride as i32,
        ldb: x_stride as i32,
        beta,
        ldc: out_stride as i32,
    };
    unsafe { act_dispatch(context, config, w, x, narrow, out_narrow, out) }
}

/// [`gemm_plain`] over [`act_dispatch`] operands.
#[allow(clippy::too_many_arguments)]
pub(crate) fn act_plain<T, O: DevicePtrMut<T>>(
    context: &GpuContext,
    x: &CudaView<'_, u8>,
    x_stride: usize,
    w: &CudaView<'_, u8>,
    w_stride: usize,
    narrow: bool,
    out_narrow: bool,
    out: &mut O,
    out_stride: usize,
    rows: usize,
    cols: usize,
    inner: usize,
    alpha: f32,
    beta: f32,
) -> Result<(), NetworkError> {
    let config = GemmConfig {
        transa: cublasOperation_t::CUBLAS_OP_N,
        transb: cublasOperation_t::CUBLAS_OP_N,
        m: cols as i32,
        n: rows as i32,
        k: inner as i32,
        alpha,
        lda: w_stride as i32,
        ldb: x_stride as i32,
        beta,
        ldc: out_stride as i32,
    };
    unsafe { act_dispatch(context, config, w, x, narrow, out_narrow, out) }
}

/// [`gemm_lhs_transposed`] over [`act_dispatch`] operands. An FP16-accumulating
/// context writes only FP16, so its callers want `out_narrow`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn act_lhs_transposed<T, O: DevicePtrMut<T>>(
    context: &GpuContext,
    d: &CudaView<'_, u8>,
    d_stride: usize,
    x: &CudaView<'_, u8>,
    x_stride: usize,
    narrow: bool,
    out_narrow: bool,
    out: &mut O,
    out_stride: usize,
    rows: usize,
    units: usize,
    cols: usize,
    alpha: f32,
    beta: f32,
) -> Result<(), NetworkError> {
    let config = GemmConfig {
        transa: cublasOperation_t::CUBLAS_OP_N,
        transb: cublasOperation_t::CUBLAS_OP_T,
        m: cols as i32,
        n: units as i32,
        k: rows as i32,
        alpha,
        lda: x_stride as i32,
        ldb: d_stride as i32,
        beta,
        ldc: out_stride as i32,
    };
    unsafe { act_dispatch(context, config, x, d, narrow, out_narrow, out) }
}

/// One GEMM of a [`grouped_gemm`] call, in cuBLAS's column-major terms, with
/// raw device addresses: `C = alpha * op(A) . op(B) + beta * C`.
#[derive(Clone, Copy)]
pub(crate) struct GroupedProblem {
    pub(crate) transa: cublasOperation_t,
    pub(crate) transb: cublasOperation_t,
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) a: u64,
    pub(crate) lda: usize,
    pub(crate) b: u64,
    pub(crate) ldb: usize,
    pub(crate) c: u64,
    pub(crate) ldc: usize,
}

/// Every problem in one `cublasGemmGroupedBatchedEx` launch: BF16 operands,
/// FP32 accumulation and a BF16 result (`C = op(A) . op(B)`). This is what
/// lets a routed layer run all of its experts' GEMMs for one projection as a
/// single launch, each expert with its own row count. The entry point takes
/// only one type for all three matrices: an FP32 `C` is
/// `CUBLAS_STATUS_NOT_SUPPORTED` on cuBLAS 13.1, sm_86.
///
/// # Safety
///
/// Every address must stay valid until the stream has run the launch, and
/// each problem must describe its buffers correctly (all three BF16).
pub(crate) unsafe fn grouped_gemm(
    context: &GpuContext,
    problems: &[GroupedProblem],
) -> Result<(), NetworkError> {
    if problems.is_empty() {
        return Ok(());
    }
    let count = problems.len();
    let int = |f: fn(&GroupedProblem) -> usize| -> Vec<i32> {
        problems.iter().map(|p| f(p) as i32).collect()
    };
    let (m, n, k) = (int(|p| p.m), int(|p| p.n), int(|p| p.k));
    let (lda, ldb, ldc) = (int(|p| p.lda), int(|p| p.ldb), int(|p| p.ldc));
    let transa: Vec<_> = problems.iter().map(|p| p.transa).collect();
    let transb: Vec<_> = problems.iter().map(|p| p.transb).collect();
    let alphas = vec![1f32; count];
    let betas = vec![0f32; count];
    let sizes = vec![1i32; count];
    // The three pointer arrays are read by the device, so they go up in one
    // copy; the shapes and scalars are read on the host.
    let mut pointers = Vec::with_capacity(3 * count);
    pointers.extend(problems.iter().map(|p| p.a));
    pointers.extend(problems.iter().map(|p| p.b));
    pointers.extend(problems.iter().map(|p| p.c));
    let pointers = context
        .stream
        .clone_htod(&pointers)
        .map_err(cuda_err("grouped GEMM pointer upload"))?;
    let (base, _guard) = pointers.device_ptr(&context.stream);
    let array = |index: usize| (base + (index * count * 8) as u64) as *const std::ffi::c_void;
    let bf16 = cublas_sys::cudaDataType_t::CUDA_R_16BF;
    unsafe {
        cublas_sys::cublasGemmGroupedBatchedEx(
            *context.blas.handle(),
            transa.as_ptr(),
            transb.as_ptr(),
            m.as_ptr(),
            n.as_ptr(),
            k.as_ptr(),
            alphas.as_ptr() as *const _,
            array(0) as *const *const _,
            bf16,
            lda.as_ptr(),
            array(1) as *const *const _,
            bf16,
            ldb.as_ptr(),
            betas.as_ptr() as *const _,
            array(2) as *const *mut _,
            bf16,
            ldc.as_ptr(),
            count as i32,
            sizes.as_ptr(),
            cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
        )
        .result()
    }
    .map_err(cuda_err("cuBLAS grouped GEMM"))
}

/// `out[rows, units] = alpha * x[rows, inner] . w[units, inner]^T + beta * out`
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rhs_transposed<
    T: 'static,
    X: DevicePtr<T>,
    W: DevicePtr<T>,
    O: DevicePtrMut<T>,
>(
    context: &GpuContext,
    x: &X,
    x_stride: usize,
    w: &W,
    w_stride: usize,
    out: &mut O,
    out_stride: usize,
    rows: usize,
    units: usize,
    inner: usize,
    alpha: T,
    beta: T,
) -> Result<(), NetworkError>
where
    CudaBlas: Gemm<T>,
{
    let config = GemmConfig {
        transa: cublasOperation_t::CUBLAS_OP_T,
        transb: cublasOperation_t::CUBLAS_OP_N,
        m: units as i32,
        n: rows as i32,
        k: inner as i32,
        alpha,
        lda: w_stride as i32,
        ldb: x_stride as i32,
        beta,
        ldc: out_stride as i32,
    };
    unsafe { gemm_dispatch(context, config, w, x, out) }
}

/// The batched twin of [`gemm_dispatch`]: the same reduced-precision compute
/// type on the same tensor cores, which the plain strided-batched entry point
/// cannot reach. Attention is the only batched caller and its matrices are the
/// narrowest in the model, so this is where the TF32 path was costing the most.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_strided_batched_dispatch<
    A: DevicePtr<f32>,
    B: DevicePtr<f32>,
    C: DevicePtrMut<f32>,
>(
    context: &GpuContext,
    config: StridedBatchedConfig<f32>,
    a: &A,
    b: &B,
    c: &mut C,
) -> Result<(), NetworkError> {
    fp8_profile::product(
        if context.mixed_precision {
            "bf16_cast"
        } else {
            "fp32"
        },
        [config.gemm.m, config.gemm.n, config.gemm.k].map(|x| x as usize),
        config.batch_size as usize,
        4,
        4,
        config.gemm.beta != 0.0,
    );
    if !context.mixed_precision {
        return unsafe { context.blas.gemm_strided_batched(config, a, b, c) }
            .map_err(cuda_err("cuBLAS batched GEMM"));
    }
    let (a_pointer, _a_guard) = a.device_ptr(&context.stream);
    let (b_pointer, _b_guard) = b.device_ptr(&context.stream);
    let (c_pointer, _c_guard) = c.device_ptr_mut(&context.stream);
    let gemm = config.gemm;
    unsafe {
        cublas::gemm_strided_batched_ex(
            *context.blas.handle(),
            gemm.transa,
            gemm.transb,
            gemm.m,
            gemm.n,
            gemm.k,
            &gemm.alpha as *const f32 as *const std::ffi::c_void,
            a_pointer as *const std::ffi::c_void,
            cublas_sys::cudaDataType_t::CUDA_R_32F,
            gemm.lda,
            config.stride_a,
            b_pointer as *const std::ffi::c_void,
            cublas_sys::cudaDataType_t::CUDA_R_32F,
            gemm.ldb,
            config.stride_b,
            &gemm.beta as *const f32 as *const std::ffi::c_void,
            c_pointer as *mut std::ffi::c_void,
            cublas_sys::cudaDataType_t::CUDA_R_32F,
            gemm.ldc,
            config.stride_c,
            config.batch_size,
            cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_16BF,
            cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        )
    }
    .map_err(cuda_err("cuBLAS batched BF16 GEMM"))
}

/// [`gemm_rhs_transposed`] over `count` independent matrices, one per sequence.
///
/// The strides are in elements and step from one sequence's block to the next,
/// which is what lets a whole batch of per-head attention GEMMs be one launch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rhs_transposed_batched<
    X: DevicePtr<f32>,
    W: DevicePtr<f32>,
    O: DevicePtrMut<f32>,
>(
    context: &GpuContext,
    x: &X,
    x_stride: usize,
    w: &W,
    w_stride: usize,
    out: &mut O,
    out_stride: usize,
    rows: usize,
    units: usize,
    inner: usize,
    alpha: f32,
    beta: f32,
    count: usize,
    x_batch_stride: usize,
    w_batch_stride: usize,
    out_batch_stride: usize,
) -> Result<(), NetworkError> {
    let config = StridedBatchedConfig {
        gemm: GemmConfig {
            transa: cublasOperation_t::CUBLAS_OP_T,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: units as i32,
            n: rows as i32,
            k: inner as i32,
            alpha,
            lda: w_stride as i32,
            ldb: x_stride as i32,
            beta,
            ldc: out_stride as i32,
        },
        batch_size: count as i32,
        stride_a: w_batch_stride as i64,
        stride_b: x_batch_stride as i64,
        stride_c: out_batch_stride as i64,
    };
    unsafe { gemm_strided_batched_dispatch(context, config, w, x, out) }
}

/// [`gemm_plain`] over `count` independent matrices, one per sequence.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_plain_batched<X: DevicePtr<f32>, W: DevicePtr<f32>, O: DevicePtrMut<f32>>(
    context: &GpuContext,
    x: &X,
    x_stride: usize,
    w: &W,
    w_stride: usize,
    out: &mut O,
    out_stride: usize,
    rows: usize,
    cols: usize,
    inner: usize,
    alpha: f32,
    beta: f32,
    count: usize,
    x_batch_stride: usize,
    w_batch_stride: usize,
    out_batch_stride: usize,
) -> Result<(), NetworkError> {
    let config = StridedBatchedConfig {
        gemm: GemmConfig {
            transa: cublasOperation_t::CUBLAS_OP_N,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: cols as i32,
            n: rows as i32,
            k: inner as i32,
            alpha,
            lda: w_stride as i32,
            ldb: x_stride as i32,
            beta,
            ldc: out_stride as i32,
        },
        batch_size: count as i32,
        stride_a: w_batch_stride as i64,
        stride_b: x_batch_stride as i64,
        stride_c: out_batch_stride as i64,
    };
    unsafe { gemm_strided_batched_dispatch(context, config, w, x, out) }
}

/// [`gemm_lhs_transposed`] over `count` independent matrices, one per sequence.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_lhs_transposed_batched<
    D: DevicePtr<f32>,
    X: DevicePtr<f32>,
    O: DevicePtrMut<f32>,
>(
    context: &GpuContext,
    d: &D,
    d_stride: usize,
    x: &X,
    x_stride: usize,
    out: &mut O,
    out_stride: usize,
    rows: usize,
    units: usize,
    cols: usize,
    alpha: f32,
    beta: f32,
    count: usize,
    d_batch_stride: usize,
    x_batch_stride: usize,
    out_batch_stride: usize,
) -> Result<(), NetworkError> {
    let config = StridedBatchedConfig {
        gemm: GemmConfig {
            transa: cublasOperation_t::CUBLAS_OP_N,
            transb: cublasOperation_t::CUBLAS_OP_T,
            m: cols as i32,
            n: units as i32,
            k: rows as i32,
            alpha,
            lda: x_stride as i32,
            ldb: d_stride as i32,
            beta,
            ldc: out_stride as i32,
        },
        batch_size: count as i32,
        stride_a: x_batch_stride as i64,
        stride_b: d_batch_stride as i64,
        stride_c: out_batch_stride as i64,
    };
    unsafe { gemm_strided_batched_dispatch(context, config, x, d, out) }
}

/// `out[rows, cols] = alpha * x[rows, inner] . w[inner, cols] + beta * out`
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_plain<T: 'static, X: DevicePtr<T>, W: DevicePtr<T>, O: DevicePtrMut<T>>(
    context: &GpuContext,
    x: &X,
    x_stride: usize,
    w: &W,
    w_stride: usize,
    out: &mut O,
    out_stride: usize,
    rows: usize,
    cols: usize,
    inner: usize,
    alpha: T,
    beta: T,
) -> Result<(), NetworkError>
where
    CudaBlas: Gemm<T>,
{
    let config = GemmConfig {
        transa: cublasOperation_t::CUBLAS_OP_N,
        transb: cublasOperation_t::CUBLAS_OP_N,
        m: cols as i32,
        n: rows as i32,
        k: inner as i32,
        alpha,
        lda: w_stride as i32,
        ldb: x_stride as i32,
        beta,
        ldc: out_stride as i32,
    };
    unsafe { gemm_dispatch(context, config, w, x, out) }
}

/// `out[units, cols] = alpha * d[rows, units]^T . x[rows, cols] + beta * out`
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_lhs_transposed<
    T: 'static,
    D: DevicePtr<T>,
    X: DevicePtr<T>,
    O: DevicePtrMut<T>,
>(
    context: &GpuContext,
    d: &D,
    d_stride: usize,
    x: &X,
    x_stride: usize,
    out: &mut O,
    out_stride: usize,
    rows: usize,
    units: usize,
    cols: usize,
    alpha: T,
    beta: T,
) -> Result<(), NetworkError>
where
    CudaBlas: Gemm<T>,
{
    let config = GemmConfig {
        transa: cublasOperation_t::CUBLAS_OP_N,
        transb: cublasOperation_t::CUBLAS_OP_T,
        m: cols as i32,
        n: units as i32,
        k: rows as i32,
        alpha,
        lda: x_stride as i32,
        ldb: d_stride as i32,
        beta,
        ldc: out_stride as i32,
    };
    unsafe { gemm_dispatch(context, config, x, d, out) }
}

#[cfg(test)]
mod tests {
    use crate::cuda_training::cuda_doctor;
    use crate::network::NetworkError;
    use crate::optimizers::Optimizer;
    use crate::transformer::{TransformerBuilder, TransformerLm};

    /// Same contract as the `cuda_training` tests: no device means the parity
    /// tests report success without running, a broken device is a failure.
    fn cuda_or_skip() -> bool {
        match cuda_doctor(0, 8192) {
            Ok(_) => true,
            Err(NetworkError::Cuda(message))
                if message.contains("NO_DEVICE") || message.contains("no CUDA-capable device") =>
            {
                crate::cuda_training::skip_without_cuda();
                false
            }
            Err(error) => panic!("CUDA is present but the CUDA doctor failed: {error}"),
        }
    }

    #[test]
    fn bf16_swiglu_tracks_wide_outputs_and_gradients_or_skips_without_device() {
        use super::{DeviceParam, GpuContext};
        use crate::{
            ffn::SwiGlu,
            gpu_model::{Gpu, backward_swiglu, forward_swiglu},
        };
        use rand::{SeedableRng, rngs::StdRng};
        use std::sync::Arc;
        if !cuda_or_skip() {
            return;
        }
        let run = |bf16| {
            let mut ctx = GpuContext::with_precision(0, true).unwrap();
            let config = Arc::get_mut(&mut ctx).unwrap();
            config.autotune = Some(Default::default());
            config.bf16_swiglu = bf16;
            let gpu = Gpu { context: &ctx };
            let (rows, d, width) = (256, 512, 768);
            let mut ffn = SwiGlu::new(d, width, &mut StdRng::seed_from_u64(509));
            for p in ffn.params_mut() {
                p.device = Some(Box::new(
                    DeviceParam::new(ctx.clone(), &p.value, false).unwrap(),
                ));
            }
            let input = |offset| {
                let values: Vec<_> = (0..rows * d)
                    .map(|i| (((i + offset) * 31) % 139) as f32 / 69. - 1.)
                    .collect();
                let wide = gpu.upload(&values).unwrap();
                gpu.narrowed(&wide.slice(..), values.len(), true).unwrap()
            };
            let x = input(0usize);
            let mut output = gpu.zeros(rows * d).unwrap();
            let cache = forward_swiglu(&gpu, &ffn, &x, &mut output, rows).unwrap();
            let mut dx = gpu.uninit(rows * d).unwrap();
            backward_swiglu(&gpu, &mut ffn, &cache, &x, &input(42), &mut dx, rows).unwrap();
            let mut results = vec![gpu.download(&output).unwrap(), gpu.download(&dx).unwrap()];
            for p in ffn.params_mut() {
                p.device
                    .as_ref()
                    .unwrap()
                    .download_grad(&mut p.grad)
                    .unwrap();
                results.push(p.grad.data.clone());
            }
            results
        };
        for (index, (actual, reference)) in run(true).iter().zip(run(false)).enumerate() {
            let energy = reference.iter().map(|x| x * x).sum::<f32>();
            let error = actual
                .iter()
                .zip(reference)
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f32>();
            let relative = (error / energy).sqrt();
            assert!(
                relative < 0.015,
                "BF16 SwiGLU tensor {index}: relative error {relative}"
            );
        }
    }

    #[test]
    fn staged_sgd_keeps_shared_weights_until_step_or_skips_without_device() {
        use super::{DeviceParam, GpuContext};
        use crate::{Matrix, gpu_model::Gpu};
        use std::sync::Arc;
        if !cuda_or_skip() {
            return;
        }
        let mut ctx = GpuContext::with_precision(0, true).unwrap();
        Arc::get_mut(&mut ctx).unwrap().autotune = Some(Default::default());
        let gpu = Gpu { context: &ctx };
        let (rows, cols) = (256, 512);
        let mut matrix = Matrix::from_vec(cols, cols, vec![2.; cols * cols]);
        let mut weight = DeviceParam::new(ctx.clone(), &matrix, false).unwrap();
        let x = gpu.upload(&vec![1.; rows * cols]).unwrap();
        let x = gpu.narrowed(&x.slice(..), rows * cols, true).unwrap();
        let grad: Vec<_> = (0..rows * cols * 2)
            .map(|i| if i % (cols * 2) < cols { 9. } else { 1. })
            .collect();
        let dy = gpu.upload(&grad).unwrap();
        let dy = gpu.narrowed(&dy.slice(..), grad.len(), true).unwrap();
        let rate = 1. / 1024.;
        for cancel in [true, false] {
            weight.fused_sgd = Some(rate);
            for _ in 0..2 {
                assert!(
                    weight
                        .stage_sgd(&dy.at(cols), cols * 2, &x.all(), rows)
                        .unwrap()
                );
            }
            weight.download_value(&mut matrix).unwrap();
            assert!(matrix.data.iter().all(|&x| x == 2.));
            if cancel {
                weight.zero_grad();
            } else {
                weight.step(&Optimizer::sgd(rate), 1, 1.);
            }
        }
        weight.download_value(&mut matrix).unwrap();
        assert!(matrix.data.iter().all(|&x| x == 1.5));
        assert!(!weight.staged && weight.fused_sgd.is_none());
    }

    /// One dense block and one MoE block, so a parity run covers both feed
    /// forward shapes as well as grouped-query attention and tied embeddings.
    ///
    /// Reduced precision is switched off. It is the library default, but these
    /// are FP32 device-against-host parity tests, and TF32 and BF16 rounding
    /// would put them a full learning-rate step apart on any parameter whose
    /// true gradient is near zero — see the note on
    /// `mixed_precision_tracks_the_fp32_device_path_or_skips_without_device`.
    fn tiny() -> TransformerBuilder {
        TransformerLm::builder()
            .vocab_size(24)
            .d_model(16)
            .n_layers(2)
            .heads(4, 2, 4)
            .d_ff(32)
            .moe_d_ff(12)
            .experts(4, 2)
            .moe_layers([1])
            .shared_expert(true)
            .max_seq_len(32)
            .optimizer(Optimizer::adam(1e-2))
            .seed(1234)
            .mixed_precision(false)
    }

    fn assert_close(label: &str, gpu: &[f32], cpu: &[f32], tolerance: f32) {
        assert_eq!(gpu.len(), cpu.len(), "{label}: length");
        for (index, (a, b)) in gpu.iter().zip(cpu).enumerate() {
            assert!(
                (a - b).abs() <= tolerance,
                "{label}[{index}]: {a} on the device vs {b} on the host"
            );
        }
    }

    #[test]
    fn single_batch_sgd_matches_explicit_accumulation_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let mut single = TransformerLm::builder()
            .vocab_size(256)
            .d_model(512)
            .n_layers(1)
            .heads(8, 4, 64)
            .d_ff(768)
            .moe_layers([])
            .max_seq_len(256)
            .optimizer(Optimizer::sgd(0.001))
            .seed(42)
            .mixed_precision(true)
            .build()
            .unwrap();
        let mut separate = single.clone();
        let tokens: Vec<u32> = (0..256).map(|i| (i * 37) % 256).collect();
        let batch = crate::TokenBatch::new(&[&tokens]).unwrap();
        single.to_cuda(0, 8192).unwrap();
        separate.to_cuda(0, 8192).unwrap();
        for _ in 0..2 {
            let a = single.train_step_batch(&batch).unwrap();
            separate.zero_grad();
            let b = separate.accumulate_step(&batch).unwrap();
            separate.step(1.);
            assert!((a.total() - b.total()).abs() < 1e-4);
        }
        single.sync_from_device().unwrap();
        separate.sync_from_device().unwrap();
        assert_eq!(single.optimizer_step(), 2);
        for (i, (a, b)) in single
            .params_mut()
            .iter()
            .zip(separate.params_mut())
            .enumerate()
        {
            assert_close(
                &format!("SGD parameter {i}"),
                &a.value.data,
                &b.value.data,
                1e-5,
            );
        }
    }

    #[test]
    fn gpu_grad_norm_matches_cpu_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let mut cpu = tiny().build().unwrap();
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        let batch = crate::batch::TokenBatch::new(&[[3u32, 8, 1, 5, 2, 7]]).unwrap();

        // A parameter that never took a gradient must read as zero rather than
        // as whatever the device buffer held before `zero_grad`.
        cpu.zero_grad();
        gpu.zero_grad();
        assert_eq!(gpu.grad_norm().unwrap(), 0.0);

        cpu.accumulate_step(&batch).unwrap();
        gpu.accumulate_step(&batch).unwrap();

        let (host, device) = (cpu.grad_norm().unwrap(), gpu.grad_norm().unwrap());
        assert!(host > 0.0);
        assert!(
            (device - host).abs() <= 1e-3 * host,
            "{device} on the device vs {host} on the host"
        );
    }

    #[test]
    fn save_bin_writes_the_device_weights_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let mut gpu = tiny().build().unwrap();
        gpu.to_cuda(0, 8192).unwrap();
        gpu.train_step(&[&[3u32, 8, 1, 5, 2, 7][..]]).unwrap();
        let path = std::env::temp_dir().join("rb_gpu_save_bin.rbw");
        gpu.save_bin(&path, crate::transformer::Precision::F32)
            .unwrap();
        let mut saved = TransformerLm::load_bin(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        gpu.sync_from_device().unwrap();
        for (device, loaded) in gpu.params_mut().iter().zip(saved.params_mut()) {
            assert_eq!(device.value.data, loaded.value.data);
        }
    }

    #[test]
    fn gpu_forward_matches_cpu_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let cpu = tiny().build().unwrap();
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        let ids = [3u32, 8, 1, 5, 2, 7];

        let (host_logits, _) = cpu.forward_train(&[&ids[..]]).unwrap();
        let (device_logits, _) = gpu.forward_train(&[&ids[..]]).unwrap();

        assert_close("logits", &device_logits.data, &host_logits.data, 1e-3);
    }

    #[test]
    fn gpu_backward_matches_cpu_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let mut cpu = tiny().build().unwrap();
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        let ids = [3u32, 8, 1, 5, 2, 7];

        let host = cpu.train_step(&[&ids[..]]).unwrap();
        let device = gpu.train_step(&[&ids[..]]).unwrap();
        gpu.sync_from_device().unwrap();

        assert!((host.total() - device.total()).abs() < 1e-3);
        for (index, (device_param, host_param)) in
            gpu.params_mut().iter().zip(cpu.params_mut()).enumerate()
        {
            assert_close(
                &format!("parameter {index}"),
                &device_param.value.data,
                &host_param.value.data,
                1e-3,
            );
        }
    }

    #[test]
    fn a_gpu_lora_step_matches_the_host_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        // BF16 folds the adapter into a narrow weight, which is its own GEMM.
        for (mixed, tolerance) in [(false, 1e-3), (true, 1e-2)] {
            lora_step_matches_the_host(mixed, tolerance, |_| {});
        }
    }

    /// QLoRA at int8: the device widens the same bytes the host multiplies,
    /// dense and routed, so both train the adapters against the same base.
    #[test]
    fn a_gpu_lora_step_on_an_int8_base_matches_the_host_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        for (mixed, tolerance) in [(false, 1e-3), (true, 1e-2)] {
            lora_step_matches_the_host(mixed, tolerance, |model| {
                model.quantize_lora_base().unwrap();
            });
        }
        // The int8 bases hold a quarter of the bytes on the device too.
        let mut model = tiny().build().unwrap();
        model
            .add_lora(crate::transformer::LoraConfig::new(4))
            .unwrap();
        let weights = model.blocks[0].attention().query.weight.len();
        assert!(model.quantize_lora_base().unwrap() > 0);
        assert!(model.has_quantized_base());
        model.to_cuda(0, 8192).unwrap();
        let device = model.blocks[0]
            .attention()
            .query
            .weight
            .device
            .as_ref()
            .unwrap();
        let (bytes, scales) = device.int8().expect("the base went up as int8");
        assert_eq!((bytes.len(), scales.len()), (weights, 16));
        assert!(
            model
                .save_bin(
                    std::env::temp_dir().join("int8-base.rbw"),
                    crate::transformer::Precision::F32
                )
                .is_err()
        );
    }

    /// QLoRA proper: the device widens the same NF4 nibbles through the same
    /// codebook as the host, and the base takes an eighth of FP32's bytes plus
    /// a scale per 64 weights.
    #[test]
    fn a_gpu_lora_step_on_an_nf4_base_matches_the_host_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let nf4 = |model: &mut TransformerLm| {
            model
                .quantize_lora_base_4bit(crate::quantized::Codebook::Nf4)
                .unwrap();
        };
        for (mixed, tolerance) in [(false, 1e-3), (true, 1e-2)] {
            lora_step_matches_the_host(mixed, tolerance, nf4);
        }
        let mut model = tiny().build().unwrap();
        model
            .add_lora(crate::transformer::LoraConfig::new(4))
            .unwrap();
        nf4(&mut model);
        assert!(model.has_quantized_base());
        model.to_cuda(0, 8192).unwrap();
        let device = model.blocks[0]
            .attention()
            .query
            .weight
            .device
            .as_ref()
            .unwrap();
        assert!(device.int8().is_none());
        let (packed, scales, levels) = device.four_bit().expect("the base went up as 4-bit");
        let (rows, cols) = (device.rows(), device.cols());
        let blocks = cols.div_ceil(crate::quantized::BLOCK);
        assert_eq!(
            (packed.len(), scales.len(), levels.len()),
            (rows * blocks * 32, rows * blocks, 16)
        );
    }

    fn lora_step_matches_the_host(
        mixed: bool,
        tolerance: f32,
        quantize: impl Fn(&mut TransformerLm),
    ) {
        let mut cpu = tiny().build().unwrap();
        cpu.add_lora(crate::transformer::LoraConfig::new(4).alpha(8.0))
            .unwrap();
        quantize(&mut cpu);
        let mut gpu = cpu.clone();
        gpu.set_mixed_precision(mixed);
        gpu.to_cuda(0, 8192).unwrap();
        let ids = [3u32, 8, 1, 5, 2, 7];
        let before = cpu.blocks[0].attention().query.weight.value.clone();

        // Two steps, not one. `up` starts at zero, so the first step is the
        // only thing that moves it off zero and the second is the first one
        // where the adapter contributes to the forward pass at all.
        for step in 0..2 {
            let host = cpu.train_step(&[&ids[..]]).unwrap();
            let device = gpu.train_step(&[&ids[..]]).unwrap();
            assert!(
                (host.total() - device.total()).abs() < tolerance,
                "mixed {mixed}, step {step}: {} on the device vs {} on the host",
                device.total(),
                host.total()
            );
        }
        gpu.sync_from_device().unwrap();

        // The frozen base is the same matrix it started as, on both paths.
        assert_close(
            "frozen base weight",
            &gpu.blocks[0].attention().query.weight.value.data,
            &before.data,
            0.0,
        );
        let adapter = gpu.blocks[0]
            .attention()
            .query
            .lora
            .as_ref()
            .expect("the query projection carries an adapter");
        assert!(
            adapter.up.value.data.iter().any(|&value| value != 0.0),
            "the device step left the adapter at its zero initialization"
        );

        // Adam divides out the gradient's scale, so a BF16 rounding that flips
        // a near-zero gradient moves that weight by a whole step: under mixed
        // precision only the loss is comparable.
        if mixed {
            return;
        }
        for (index, (device_param, host_param)) in
            gpu.params_mut().iter().zip(cpu.params_mut()).enumerate()
        {
            assert_close(
                &format!("parameter {index}"),
                &device_param.value.data,
                &host_param.value.data,
                1e-3,
            );
        }
    }

    #[test]
    fn a_batched_gpu_forward_matches_the_host_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let cpu = tiny().build().unwrap();
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        let batch = [vec![3u32, 8, 1, 5, 2, 7], vec![9, 4, 4, 0, 11, 6]];

        let (host_logits, _) = cpu.forward_train(&batch).unwrap();
        let (device_logits, _) = gpu.forward_train(&batch).unwrap();

        assert_eq!(device_logits.rows, 12);
        assert_close(
            "batched logits",
            &device_logits.data,
            &host_logits.data,
            1e-3,
        );
    }

    /// Padding exercises the two places where a row is not independent: the
    /// router, which must leave a pad row unrouted and out of the balancing
    /// statistics, and the loss.
    #[test]
    fn a_padded_gpu_batch_matches_the_host_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let cpu = tiny().build().unwrap();
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        let batch = [vec![3u32, 8, 1, 5, 2, 7], vec![9, 4, 4], vec![2, 6]];

        let (host_logits, host_cache) = cpu.forward_train(&batch).unwrap();
        let (device_logits, device_cache) = gpu.forward_train(&batch).unwrap();

        assert_close(
            "padded logits",
            &device_logits.data,
            &host_logits.data,
            1e-3,
        );
        assert!(
            (device_cache.auxiliary_loss() - host_cache.auxiliary_loss()).abs() < 1e-4,
            "auxiliary loss {} on the device vs {} on the host",
            device_cache.auxiliary_loss(),
            host_cache.auxiliary_loss()
        );
    }

    #[test]
    fn a_batched_gpu_train_step_matches_the_host_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let mut cpu = tiny().build().unwrap();
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        let batch = [
            vec![3u32, 8, 1, 5, 2, 7],
            vec![9, 4, 4, 0, 11, 6],
            vec![2, 6, 1],
        ];

        let host = cpu.train_step(&batch).unwrap();
        let device = gpu.train_step(&batch).unwrap();
        gpu.sync_from_device().unwrap();

        assert!((host.lm_loss - device.lm_loss).abs() < 1e-3);
        assert!((host.auxiliary_loss - device.auxiliary_loss).abs() < 1e-4);
        for (index, (device_param, host_param)) in
            gpu.params_mut().iter().zip(cpu.params_mut()).enumerate()
        {
            assert_close(
                &format!("parameter {index}"),
                &device_param.value.data,
                &host_param.value.data,
                1e-3,
            );
        }
    }

    /// The `adam8` kernel against the same block-wise 8-bit Adam on the host,
    /// over steps whose gradients span six decades, with a partial last
    /// block. A kernel that rescales with the previous step's block maximum,
    /// or rounds to the wrong level, fails it.
    #[test]
    fn an_8bit_adam_step_matches_the_host_or_skips_without_device() {
        use super::{DeviceParam, GpuContext, dequantize8, dynamic_map, quantize8};
        use crate::matrix::Matrix;
        if !cuda_or_skip() {
            return;
        }
        let (rows, cols) = (3, 300);
        let mut value = Matrix::new(rows, cols);
        for (index, weight) in value.data.iter_mut().enumerate() {
            *weight = ((index * 37 % 101) as f32 / 50.0) - 1.0;
        }
        let context = GpuContext::new(0).unwrap();
        let mut device = DeviceParam::new(context.clone(), &value, false).unwrap();
        device.set_8bit_moments(true).unwrap();
        let (learning_rate, beta1, beta2, epsilon, weight_decay) = (1e-2, 0.9, 0.999, 1e-8, 0.01);
        let optimizer = Optimizer::Adam {
            learning_rate,
            beta1,
            beta2,
            epsilon,
            weight_decay,
        };
        let maps = [dynamic_map(true), dynamic_map(false)];
        let len = rows * cols;
        let mut host = value.data.clone();
        let mut state = [
            quantize8(&vec![0.0; len], &maps[0]),
            quantize8(&vec![0.0; len], &maps[1]),
        ];
        for step in 1..=5 {
            // The device holds -dL/dw; the host reference works in the same sign.
            let negated: Vec<f32> = (0..len)
                .map(|index| {
                    let decade = 10f32.powi((index % 7) as i32 - 6);
                    decade * (((index * 13 + step * 29) % 17) as f32 - 8.0)
                })
                .collect();
            device.grad_beta();
            context
                .stream
                .memcpy_htod(&negated, device.negated_grad_mut())
                .unwrap();
            device.step(&optimizer, step, 1.0);

            let first = dequantize8(&state[0].0, &state[0].1, &maps[0]);
            let second = dequantize8(&state[1].0, &state[1].1, &maps[1]);
            let correction1 = 1.0 - beta1.powi(step as i32);
            let correction2 = 1.0 - beta2.powi(step as i32);
            let (mut new_first, mut new_second) = (vec![0.0; len], vec![0.0; len]);
            for index in 0..len {
                let gradient = negated[index];
                let moment1 = beta1 * first[index] + (1.0 - beta1) * gradient;
                let moment2 = beta2 * second[index] + (1.0 - beta2) * gradient * gradient;
                host[index] -= learning_rate * weight_decay * host[index];
                host[index] += learning_rate * (moment1 / correction1)
                    / ((moment2 / correction2).sqrt() + epsilon);
                new_first[index] = moment1;
                new_second[index] = moment2;
            }
            state = [
                quantize8(&new_first, &maps[0]),
                quantize8(&new_second, &maps[1]),
            ];
        }
        context.check().unwrap();

        let mut weights = Matrix::new(rows, cols);
        device.download_value(&mut weights).unwrap();
        assert_close("weights", &weights.data, &host, 1e-5);
        let (mut first, mut second) = (Matrix::new(rows, cols), Matrix::new(rows, cols));
        device.download_moments(&mut first, &mut second).unwrap();
        let expected_first: Vec<f32> = dequantize8(&state[0].0, &state[0].1, &maps[0])
            .iter()
            .map(|v| -v)
            .collect();
        assert_close("first moment", &first.data, &expected_first, 1e-6);
        let expected_second = dequantize8(&state[1].0, &state[1].1, &maps[1]);
        assert_close("second moment", &second.data, &expected_second, 1e-9);

        // Back to FP32 the moments carry over as they were.
        device.set_8bit_moments(false).unwrap();
        let (mut again1, mut again2) = (Matrix::new(rows, cols), Matrix::new(rows, cols));
        device.download_moments(&mut again1, &mut again2).unwrap();
        assert_eq!(again1.data, first.data);
        assert_eq!(again2.data, second.data);
    }

    /// 8-bit Adam state chosen before `to_cuda` keeps the pool near the live
    /// 10 bytes a weight (value, gradient, two 8-bit moments) during and
    /// after the upload, never the 16 of FP32 moments.
    #[test]
    fn eight_bit_state_chosen_before_upload_never_holds_fp32_moments_or_skips_without_device() {
        use crate::cuda_training::reserved_high_water;
        if !cuda_or_skip() {
            return;
        }
        let mut model = TransformerLm::builder()
            .vocab_size(8192)
            .d_model(512)
            .n_layers(4)
            .heads(8, 4, 64)
            .d_ff(2048)
            .moe_layers([])
            .max_seq_len(64)
            .seed(3)
            .build()
            .unwrap();
        let weights = model.parameter_counts().total as u64;
        // Asked for before the upload, the 8-bit state replaces each weight's
        // FP32 moments as it lands: neither the peak nor what stays reserved
        // reaches the 16 bytes a weight the FP32 state would hold.
        model.set_8bit_optimizer_state(true).unwrap();
        crate::cuda_training::release_freed_memory(0).unwrap();
        reserved_high_water(0).unwrap();
        model.to_cuda(0, 8192).unwrap();
        let peak = reserved_high_water(0).unwrap();
        let reserved = reserved_high_water(0).unwrap();
        for (what, bytes) in [("peak", peak), ("held", reserved)] {
            assert!(
                bytes < weights * 13,
                "{what}: {} MiB for {weights} weights",
                bytes >> 20
            );
        }
    }

    /// The whole model with 8-bit Adam state trains like the FP32 state on the
    /// device: the losses stay within a few percent over 30 steps.
    #[test]
    fn a_model_with_8bit_optimizer_state_trains_like_fp32_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let mut full = tiny().build().unwrap();
        full.to_cuda(0, 8192).unwrap();
        let mut small = full.clone();
        small.set_8bit_optimizer_state(true).unwrap();
        let batch = [
            vec![3u32, 8, 1, 5, 2, 7, 9, 4],
            vec![9, 4, 4, 0, 11, 6, 2, 1],
        ];
        let (mut first, mut last) = (0.0, (0.0, 0.0));
        for step in 0..30 {
            let a = full.train_step(&batch).unwrap().lm_loss;
            let b = small.train_step(&batch).unwrap().lm_loss;
            if step == 0 {
                first = a;
            }
            last = (a, b);
        }
        assert!(
            last.0 < 0.5 * first,
            "FP32 state did not train: {first} to {}",
            last.0
        );
        assert!(
            (last.1 - last.0).abs() <= 0.05 * last.0 + 0.02,
            "8-bit state ends at {} against {} for FP32",
            last.1,
            last.0
        );
    }

    /// The fused head kernels carry the z-loss term and its gradient, in both
    /// widths. The weight is large so the term moves the gradient far outside
    /// the tolerance if either the value or the gradient is wrong.
    #[test]
    fn expert_loads_on_the_device_match_the_host_or_skip_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let batch =
            crate::batch::TokenBatch::new(&[vec![3u32, 8, 1, 5, 2, 7], vec![9, 4, 4, 0]]).unwrap();
        let cpu = tiny().build().unwrap();
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        let host = cpu.forward_batch(&batch).unwrap().1.expert_loads();
        let device = gpu.forward_batch(&batch).unwrap().1.expert_loads();
        assert_eq!(host.len(), 1);
        assert_eq!(device, host);
    }

    /// The grouped expert GEMMs (one launch per projection across all
    /// experts) train like the per-expert GEMMs they replace, at 16 experts
    /// with top-4 routing and ragged loads that leave some experts empty, and
    /// both stay with the host.
    #[test]
    fn grouped_expert_gemms_match_the_per_expert_path_or_skip_without_device() {
        use crate::gpu_model::{GROUPED_PASSES, PER_EXPERT_GEMMS};
        if !cuda_or_skip() {
            return;
        }
        let batch = [vec![3u32, 8, 1, 5, 2, 7], vec![9, 4, 4, 0, 11, 6]];
        // SGD, so a parameter's drift is the learning rate times its gradient
        // error; Adam's first steps are near sign(g) and would flip on noise.
        let build = || {
            tiny()
                .experts(16, 4)
                .mixed_precision(true)
                .optimizer(Optimizer::sgd(0.1))
                .build()
                .unwrap()
        };
        let mut cpu = build();
        let loads = cpu
            .forward_batch(&crate::batch::TokenBatch::new(&batch).unwrap())
            .unwrap()
            .1
            .expert_loads();
        assert_eq!(loads[0].len(), 16);
        assert!(
            loads[0].contains(&0.0),
            "every expert got a token: {loads:?}"
        );

        let run = |per_expert: bool| {
            PER_EXPERT_GEMMS.set(per_expert);
            let mut gpu = build();
            gpu.to_cuda(0, 8192).unwrap();
            let device_loads = gpu
                .forward_batch(&crate::batch::TokenBatch::new(&batch).unwrap())
                .unwrap()
                .1
                .expert_loads();
            let losses: Vec<f32> = (0..3)
                .map(|_| gpu.train_step(&batch).unwrap().lm_loss)
                .collect();
            PER_EXPERT_GEMMS.set(false);
            gpu.sync_from_device().unwrap();
            let params: Vec<Vec<f32>> = gpu
                .params_mut()
                .iter()
                .map(|param| param.value.data.clone())
                .collect();
            (device_loads, losses, params)
        };
        let (old_loads, old_losses, old_params) = run(true);
        let before = GROUPED_PASSES.get();
        let (new_loads, new_losses, new_params) = run(false);
        // A forward and three steps of forward and backward.
        assert_eq!(GROUPED_PASSES.get() - before, 7);
        // BF16 routing may break a near-tie the other way from the host, so
        // the device loads are checked against the host in FP32.
        assert_eq!(new_loads, old_loads);
        assert!(new_loads[0].contains(&0.0));
        let mut wide = tiny().experts(16, 4).build().unwrap();
        wide.to_cuda(0, 8192).unwrap();
        let wide_loads = wide
            .forward_batch(&crate::batch::TokenBatch::new(&batch).unwrap())
            .unwrap()
            .1
            .expert_loads();
        let host_loads = tiny()
            .experts(16, 4)
            .build()
            .unwrap()
            .forward_batch(&crate::batch::TokenBatch::new(&batch).unwrap())
            .unwrap()
            .1
            .expert_loads();
        assert_eq!(wide_loads, host_loads);
        let host: Vec<f32> = (0..3)
            .map(|_| cpu.train_step(&batch).unwrap().lm_loss)
            .collect();
        for step in 0..3 {
            assert!(
                (new_losses[step] - old_losses[step]).abs() < 1e-2,
                "step {step}: grouped {} vs per expert {}",
                new_losses[step],
                old_losses[step]
            );
            assert!(
                (new_losses[step] - host[step]).abs() < 2e-2,
                "step {step}: grouped {} vs host {}",
                new_losses[step],
                host[step]
            );
        }
        for (index, (new, old)) in new_params.iter().zip(&old_params).enumerate() {
            assert_close(&format!("parameter {index}"), new, old, 2e-3);
        }
    }

    #[test]
    fn a_z_loss_step_on_the_device_matches_the_host_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let batch = [vec![3u32, 8, 1, 5, 2, 7], vec![9, 4, 4, 0, 11, 6]];
        let without = tiny().build().unwrap().train_step(&batch).unwrap();
        for (mixed, tolerance) in [(false, 1e-3), (true, 1e-2)] {
            let mut cpu = tiny().z_loss(0.1).build().unwrap();
            let mut gpu = cpu.clone();
            gpu.set_mixed_precision(mixed);
            gpu.to_cuda(0, 8192).unwrap();

            let host = cpu.train_step(&batch).unwrap();
            let device = gpu.train_step(&batch).unwrap();
            assert!(host.auxiliary_loss > without.auxiliary_loss + 0.5);
            assert!((host.lm_loss - device.lm_loss).abs() < tolerance);
            assert!(
                (host.auxiliary_loss - device.auxiliary_loss).abs() < tolerance,
                "mixed {mixed}: {} on the device vs {} on the host",
                device.auxiliary_loss,
                host.auxiliary_loss
            );
            // As in the LoRA test: under BF16 only the loss is comparable.
            if mixed {
                continue;
            }
            gpu.sync_from_device().unwrap();
            for (index, (device_param, host_param)) in
                gpu.params_mut().iter().zip(cpu.params_mut()).enumerate()
            {
                assert_close(
                    &format!("parameter {index}"),
                    &device_param.value.data,
                    &host_param.value.data,
                    1e-3,
                );
            }
        }
    }

    /// The ratios read the device weights, not the stale host copies, which
    /// would report a step of zero everywhere.
    #[test]
    fn update_ratios_on_the_device_match_the_host_or_skip_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let batch = crate::batch::TokenBatch::new(&[[3u32, 8, 1, 5, 2, 7]]).unwrap();
        let mut cpu = tiny().build().unwrap();
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        // Two steps, so the second measures a device step taken after the
        // host copies went stale.
        for model in [&mut cpu, &mut gpu] {
            model.train_step_batch(&batch).unwrap();
            model.accumulate_step(&batch).unwrap();
        }
        let host = cpu.step_with_update_ratios(1.0).unwrap();
        let device = gpu.step_with_update_ratios(1.0).unwrap();
        assert!(host.iter().any(|&ratio| ratio > 0.0));
        assert_close("update ratios", &device, &host, 1e-3);
    }

    /// Adam's moments cross with the weights in both directions, so a run
    /// that moves mid-training takes the steps it would have taken in place.
    #[test]
    fn adam_moments_survive_a_move_each_way_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let mut host = tiny().build().unwrap();
        let mut moved = host.clone();
        let batch = [vec![3u32, 8, 1, 5, 2, 7], vec![9, 4, 4, 0, 11, 6]];

        host.train_step(&batch).unwrap();
        moved.train_step(&batch).unwrap();
        moved.to_cuda(0, 8192).unwrap();
        host.train_step(&batch).unwrap();
        moved.train_step(&batch).unwrap();
        moved.to_cpu().unwrap();
        host.train_step(&batch).unwrap();
        moved.train_step(&batch).unwrap();

        for (index, (moved_param, host_param)) in
            moved.params_mut().iter().zip(host.params_mut()).enumerate()
        {
            assert_close(
                &format!("parameter {index}"),
                &moved_param.value.data,
                &host_param.value.data,
                1e-3,
            );
        }
    }

    /// Lion moves every weight by exactly the learning rate, so a sign taken
    /// the wrong way round is off by twice that, far outside the band.
    #[test]
    fn a_lion_step_on_the_device_matches_the_host_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let mut cpu = tiny()
            .optimizer(Optimizer::lion_with_weight_decay(1e-2, 0.1))
            .build()
            .unwrap();
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        let batch = [vec![3u32, 8, 1, 5, 2, 7], vec![9, 4, 4, 0, 11, 6]];

        for _ in 0..2 {
            cpu.train_step(&batch).unwrap();
            gpu.train_step(&batch).unwrap();
        }
        gpu.sync_from_device().unwrap();

        for (index, (device_param, host_param)) in
            gpu.params_mut().iter().zip(cpu.params_mut()).enumerate()
        {
            assert_close(
                &format!("parameter {index}"),
                &device_param.value.data,
                &host_param.value.data,
                1e-3,
            );
        }
    }

    /// Muon's Newton-Schulz runs as cuBLAS GEMMs on the device. The tiny
    /// model has wide (8x16) and tall (32x16, 12x16) hidden matrices, so both
    /// layouts of the iteration are covered, and the embedding, router and
    /// gains take the AdamW half.
    #[test]
    fn a_muon_step_on_the_device_matches_the_host_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let mut cpu = tiny()
            .optimizer(Optimizer::muon(1e-2, 0.1))
            .build()
            .unwrap();
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        let batch = [vec![3u32, 8, 1, 5, 2, 7], vec![9, 4, 4, 0, 11, 6]];

        for _ in 0..3 {
            cpu.train_step(&batch).unwrap();
            gpu.train_step(&batch).unwrap();
        }
        gpu.sync_from_device().unwrap();

        let mut hidden = 0;
        for (index, (device_param, host_param)) in gpu
            .params_mut()
            .iter_mut()
            .zip(cpu.params_mut())
            .enumerate()
        {
            assert_close(
                &format!("parameter {index}"),
                &device_param.value.data,
                &host_param.value.data,
                1e-4,
            );
            let is_hidden = host_param.hidden_matrix;
            let (host_first, host_second) = host_param.moments().unwrap();
            let (host_first, host_second) = (host_first.clone(), host_second.clone());
            let (first, second) = device_param.moments().unwrap();
            assert_close(
                &format!("moment1 {index}"),
                &first.data,
                &host_first.data,
                1e-4,
            );
            assert_close(
                &format!("moment2 {index}"),
                &second.data,
                &host_second.data,
                1e-4,
            );
            hidden += is_hidden as usize;
        }
        assert!(hidden > 0);
    }

    /// 8-bit state is for the AdamW group; the Muon group keeps its FP32
    /// momentum, so the two coexist and the model still trains.
    #[test]
    fn muon_with_8bit_adam_state_steps_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let mut full = tiny()
            .optimizer(Optimizer::muon(1e-2, 0.0))
            .build()
            .unwrap();
        full.to_cuda(0, 8192).unwrap();
        let mut small = full.clone();
        small.set_8bit_optimizer_state(true).unwrap();
        for param in small.params_mut() {
            if let Some(device) = &param.device {
                assert_eq!(
                    device.moments8.is_some(),
                    !param.hidden_matrix,
                    "8-bit state on the AdamW group only"
                );
            }
        }
        let batch = [
            vec![3u32, 8, 1, 5, 2, 7, 9, 4],
            vec![9, 4, 4, 0, 11, 6, 2, 1],
        ];
        let (mut first, mut last) = (0.0, (0.0, 0.0));
        for step in 0..30 {
            let a = full.train_step(&batch).unwrap().lm_loss;
            let b = small.train_step(&batch).unwrap().lm_loss;
            if step == 0 {
                first = a;
            }
            last = (a, b);
        }
        assert!(
            last.0 < 0.5 * first,
            "Muon did not train: {first} to {}",
            last.0
        );
        assert!(
            (last.1 - last.0).abs() <= 0.05 * last.0 + 0.02,
            "with 8-bit AdamW state Muon ends at {} against {}",
            last.1,
            last.0
        );
    }

    fn muon_tiny_on_device() -> TransformerLm {
        let mut model = tiny()
            .optimizer(Optimizer::muon(1e-2, 0.0))
            .build()
            .unwrap();
        model.to_cuda(0, 8192).unwrap();
        model
    }

    /// The rounding BF16 storage adds to each step is far below what a step
    /// adds to the momentum, and Newton-Schulz discards scale, so training
    /// follows the FP32 run.
    #[test]
    fn bf16_momentum_tracks_fp32_momentum_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let mut full = muon_tiny_on_device();
        let mut narrow = full.clone();
        narrow.set_bf16_muon_momentum(true).unwrap();
        // A fresh batch every step from a noisy rule (the next token is
        // 3t + 1 mod 24 three times in four, else uniform), so nothing can be
        // memorized and both runs settle at the noise floor, where a 1% band
        // is meaningful. On memorizable data the loss heads for zero and any
        // perturbation, rounding or not, moves it by more than 1%.
        let mut state = 12345u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 8
        };
        let batches: Vec<Vec<Vec<u32>>> = (0..200)
            .map(|_| {
                (0..4)
                    .map(|_| {
                        let mut token = next() % 24;
                        (0..16)
                            .map(|_| {
                                let current = token;
                                token = match next() % 4 {
                                    0 => next() % 24,
                                    _ => (3 * token + 1) % 24,
                                };
                                current
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        // The final loss is the mean over the last 20 steps.
        let (mut first, mut last) = (0.0, (0.0, 0.0));
        for step in 0..200 {
            let batch = &batches[step % batches.len()];
            let a = full.train_step(batch).unwrap().lm_loss;
            let b = narrow.train_step(batch).unwrap().lm_loss;
            if step == 0 {
                first = a;
            }
            if step >= 180 {
                last.0 += a / 20.0;
                last.1 += b / 20.0;
            }
        }
        assert!(last.0 < first, "Muon did not train: {first} to {}", last.0);
        assert!(
            (last.1 - last.0).abs() <= 0.01 * last.0,
            "BF16 momentum ends at {} against {} in FP32",
            last.1,
            last.0
        );
    }

    /// Saved state is FP32 either way: a BF16 run's file restores into an
    /// FP32 model and back, each time to the BF16 grid it was saved from.
    #[test]
    fn bf16_momentum_round_trips_through_a_checkpoint_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let batch = [vec![3u32, 8, 1, 5, 2, 7], vec![9, 4, 4, 0, 11, 6]];
        let mut model = muon_tiny_on_device();
        model.set_bf16_muon_momentum(true).unwrap();
        for _ in 0..3 {
            model.train_step(&batch).unwrap();
        }
        let path = std::env::temp_dir().join("rusting_brain_bf16_momentum.bin");
        model.save_optimizer_state(&path).unwrap();
        let mut fp32 = muon_tiny_on_device();
        fp32.load_optimizer_state(&path).unwrap();
        let mut narrow = muon_tiny_on_device();
        narrow.set_bf16_muon_momentum(true).unwrap();
        narrow.load_optimizer_state(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        let mut hidden = 0;
        for ((from, fp32), narrow) in model
            .params_mut()
            .iter_mut()
            .zip(fp32.params_mut())
            .zip(narrow.params_mut())
        {
            let is_hidden = from.hidden_matrix;
            let saved = from.moments().unwrap().0.clone();
            assert_eq!(&saved, fp32.moments().unwrap().0);
            assert_eq!(&saved, narrow.moments().unwrap().0);
            if is_hidden {
                assert!(saved.data.iter().any(|&value| value != 0.0));
                hidden += 1;
            }
        }
        assert!(hidden > 0);
        // And the restored BF16 model keeps training.
        narrow.train_step(&batch).unwrap();
    }

    #[test]
    fn bf16_momentum_takes_half_the_bytes_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let mut full = muon_tiny_on_device();
        let mut narrow = full.clone();
        narrow.set_bf16_muon_momentum(true).unwrap();
        let mut hidden = 0;
        for (a, b) in full.params_mut().iter().zip(narrow.params_mut()) {
            let (Some(a_device), Some(b_device)) = (&a.device, &b.device) else {
                continue;
            };
            let (wide, slim) = (a_device.momentum_bytes(), b_device.momentum_bytes());
            match a.hidden_matrix {
                true => {
                    assert_eq!(wide, 4 * a.value.data.len());
                    assert_eq!(slim, 2 * a.value.data.len());
                    hidden += 1;
                }
                false => assert_eq!(wide, slim, "the AdamW group is untouched"),
            }
        }
        assert!(hidden > 0);
        // And back to FP32.
        narrow.set_bf16_muon_momentum(false).unwrap();
        for param in narrow.params_mut() {
            if let (true, Some(device)) = (param.hidden_matrix, &param.device) {
                assert_eq!(device.momentum_bytes(), 4 * param.value.data.len());
            }
        }
    }

    /// The fused head runs in row chunks, so a batch split across several of
    /// them has to give the same loss and the same weights as one that is not.
    #[test]
    fn a_chunked_gpu_head_matches_the_host_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let mut cpu = tiny().build().unwrap();
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        let batch = [
            vec![3u32, 8, 1, 5, 2, 7],
            vec![9, 4, 4, 0, 11, 6],
            vec![2, 6, 1],
        ];

        // 18 rows in 5-row chunks: four chunks, the last one short.
        crate::gpu_model::CHUNK_ROWS_OVERRIDE.store(5, std::sync::atomic::Ordering::Relaxed);
        let host = cpu.train_step(&batch).unwrap();
        let device = gpu.train_step(&batch).unwrap();
        crate::gpu_model::CHUNK_ROWS_OVERRIDE.store(0, std::sync::atomic::Ordering::Relaxed);
        gpu.sync_from_device().unwrap();

        assert!(
            (host.lm_loss - device.lm_loss).abs() < 1e-3,
            "chunked loss {} on the device vs {} on the host",
            device.lm_loss,
            host.lm_loss
        );
        for (index, (device_param, host_param)) in
            gpu.params_mut().iter().zip(cpu.params_mut()).enumerate()
        {
            assert_close(
                &format!("parameter {index}"),
                &device_param.value.data,
                &host_param.value.data,
                1e-3,
            );
        }
    }

    /// The reduced-precision path against the FP32 one, over two steps and
    /// several head chunks.
    ///
    /// Two roundings are in play. TF32 keeps FP32's exponent but truncates
    /// both GEMM inputs to a 10-bit mantissa, so a dot product carries about
    /// `2^-11` relative error per term where FP32 carries `2^-24`. The BF16
    /// head is coarser still at `2^-8`, and its logits, its cross-entropy and
    /// both of its gradient products are all stored that way. The tolerance
    /// here is therefore two orders of magnitude looser than the FP32 parity
    /// tests use.
    ///
    /// The chunk override splits the head over four chunks, the last one
    /// short, which is what exercises the BF16 weight gradient being widened
    /// and accumulated into the FP32 gradient once per chunk.
    ///
    /// Weights are deliberately not compared. Adam divides by the gradient's
    /// own magnitude, so a parameter whose true gradient is around zero gets a
    /// full learning-rate step in whichever direction the rounding noise
    /// points, and the two paths end up an entire `lr` apart on entries that
    /// barely affect the model. That is a property of the optimizer, not a
    /// sign that the flag computes a different function. What the flag must
    /// not do is change the function being computed, and on a 32k vocabulary
    /// the two loss curves stay together to four decimal places for twenty
    /// steps; `examples/bf16_loss_check.rs` is that check at a scale too slow
    /// for a unit test.
    #[test]
    fn mixed_precision_tracks_the_fp32_device_path_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let mut baseline = tiny().build().unwrap();
        let mut reduced = tiny().mixed_precision(true).build().unwrap();
        assert_eq!(
            baseline, reduced,
            "the two models start from the same weights"
        );
        baseline.to_cuda(0, 8192).unwrap();
        reduced.to_cuda(0, 8192).unwrap();
        let batch = [
            vec![3u32, 8, 1, 5, 2, 7],
            vec![9, 4, 4, 0, 11, 6],
            vec![2, 6, 1],
        ];

        crate::gpu_model::CHUNK_ROWS_OVERRIDE.store(5, std::sync::atomic::Ordering::Relaxed);
        for step in 0..2 {
            let exact = baseline.train_step(&batch).unwrap();
            let approximate = reduced.train_step(&batch).unwrap();
            assert!(
                (exact.lm_loss - approximate.lm_loss).abs() < 1e-2,
                "step {step}: reduced-precision loss {} vs FP32 {}",
                approximate.lm_loss,
                exact.lm_loss
            );
        }
        crate::gpu_model::CHUNK_ROWS_OVERRIDE.store(0, std::sync::atomic::Ordering::Relaxed);
    }

    /// Several steps in a row, which is where a stale cache or a gradient that
    /// is not cleared would show up.
    #[test]
    fn repeated_gpu_batched_steps_stay_in_step_with_the_host_or_skip_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let mut cpu = tiny().build().unwrap();
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        let batch = [vec![3u32, 8, 1, 5], vec![9, 4, 4, 0]];

        for step in 0..4 {
            let host = cpu.train_step(&batch).unwrap();
            let device = gpu.train_step(&batch).unwrap();
            assert!(
                (host.total() - device.total()).abs() < 2e-3,
                "step {step}: {} on the device vs {} on the host",
                device.total(),
                host.total()
            );
        }

        gpu.sync_from_device().unwrap();
        for (index, (device_param, host_param)) in
            gpu.params_mut().iter().zip(cpu.params_mut()).enumerate()
        {
            assert_close(
                &format!("parameter {index}"),
                &device_param.value.data,
                &host_param.value.data,
                2e-3,
            );
        }
    }

    /// ProRes factors on both blocks, the dense one and the routed one: the
    /// forward pass, a training step with and without recomputed activations,
    /// and a cached decode all have to agree with the host.
    #[test]
    fn residual_scales_on_the_device_match_the_host_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let scales = [0.5, 0.25];
        let ids = [3u32, 8, 1, 5, 2, 7];
        for checkpoint in [false, true] {
            let mut cpu = tiny().build().unwrap();
            cpu.set_residual_scales(&scales).unwrap();
            let mut gpu = cpu.clone();
            if checkpoint {
                gpu.set_checkpoint([0, 1]);
            }
            gpu.to_cuda(0, 8192).unwrap();

            let (host_logits, _) = cpu.forward_train(&[&ids[..]]).unwrap();
            let (device_logits, _) = gpu.forward_train(&[&ids[..]]).unwrap();
            assert_close("logits", &device_logits.data, &host_logits.data, 1e-3);

            let mut host_decoder = cpu.decoder();
            let mut device_decoder = gpu.decoder();
            for turn in [&ids[..4], &ids[4..5]] {
                host_decoder.feed(turn).unwrap();
                device_decoder.feed(turn).unwrap();
                assert_close(
                    "decoded logits",
                    device_decoder.logits().unwrap(),
                    host_decoder.logits().unwrap(),
                    1e-3,
                );
            }
            drop(device_decoder);

            let host = cpu.train_step(&[&ids[..]]).unwrap();
            let device = gpu.train_step(&[&ids[..]]).unwrap();
            gpu.sync_from_device().unwrap();
            assert!((host.total() - device.total()).abs() < 1e-3);
            for (index, (device_param, host_param)) in
                gpu.params_mut().iter().zip(cpu.params_mut()).enumerate()
            {
                assert_close(
                    &format!("checkpoint {checkpoint}, parameter {index}"),
                    &device_param.value.data,
                    &host_param.value.data,
                    1e-3,
                );
            }
        }

        // BF16 activations: the scaled model still tracks the host, and the
        // factors are not silently dropped (unit scales land far from it).
        let mut cpu = tiny().mixed_precision(true).build().unwrap();
        let mut gpu = cpu.clone();
        cpu.set_residual_scales(&scales).unwrap();
        gpu.to_cuda(0, 8192).unwrap();
        let (host_logits, _) = cpu.forward_train(&[&ids[..]]).unwrap();
        let (unscaled, _) = gpu.forward_train(&[&ids[..]]).unwrap();
        gpu.set_residual_scales(&scales).unwrap();
        let (device_logits, _) = gpu.forward_train(&[&ids[..]]).unwrap();
        assert_close("BF16 logits", &device_logits.data, &host_logits.data, 5e-3);
        let gap = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f32::max)
        };
        assert!(gap(&unscaled.data, &host_logits.data) > 2e-2);

        let batch = crate::batch::TokenBatch::new(&[ids]).unwrap();
        cpu.zero_grad();
        gpu.zero_grad();
        cpu.accumulate_step(&batch).unwrap();
        gpu.accumulate_step(&batch).unwrap();
        let (host, device) = (cpu.grad_norm().unwrap(), gpu.grad_norm().unwrap());
        assert!(
            (device - host).abs() <= 2e-2 * host,
            "BF16 gradient norm: {device} on the device vs {host} on the host"
        );
    }

    /// Recomputing both blocks in the backward pass, the routed one included,
    /// must train exactly like keeping their activations.
    #[test]
    fn checkpointed_blocks_train_like_kept_ones_or_skip_without_device() {
        if !cuda_or_skip() {
            return;
        }
        for mixed in [false, true] {
            let mut kept = tiny().mixed_precision(mixed).build().unwrap();
            let mut recomputed = kept.clone();
            recomputed.set_checkpoint([0, 1]);
            kept.to_cuda(0, 8192).unwrap();
            recomputed.to_cuda(0, 8192).unwrap();
            let batch = [vec![3u32, 8, 1, 5, 2], vec![9, 4, 4, 0]];

            for step in 0..3 {
                let a = kept.train_step(&batch).unwrap();
                let b = recomputed.train_step(&batch).unwrap();
                assert!(
                    (a.total() - b.total()).abs() < 1e-5,
                    "mixed {mixed}, step {step}: {} recomputed vs {} kept",
                    b.total(),
                    a.total()
                );
            }
            let batch = crate::batch::TokenBatch::new(&[vec![3u32, 8, 1, 5]]).unwrap();
            let a = kept.forward_batch(&batch).unwrap().1.expert_loads();
            let b = recomputed.forward_batch(&batch).unwrap().1.expert_loads();
            assert_eq!(a.len(), 1);
            assert_eq!(a, b);

            kept.sync_from_device().unwrap();
            recomputed.sync_from_device().unwrap();
            for (index, (a, b)) in kept
                .params_mut()
                .iter()
                .zip(recomputed.params_mut())
                .enumerate()
            {
                assert_close(
                    &format!("parameter {index}"),
                    &b.value.data,
                    &a.value.data,
                    1e-4,
                );
            }
        }
    }

    #[test]
    fn a_cached_decode_on_the_device_matches_the_host_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        let cpu = tiny().build().unwrap();
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        let ids = [3u32, 8, 1, 5];

        let mut host_caches = cpu.new_mixer_states();
        let mut device_caches = gpu.new_mixer_states();
        let host = cpu.forward_cached(&ids, &mut host_caches).unwrap();
        let device = gpu.forward_cached(&ids, &mut device_caches).unwrap();

        assert_close("prefill logits", &device.data, &host.data, 1e-3);
    }

    #[test]
    fn to_cuda_fails_closed_without_a_device() {
        if cuda_or_skip() {
            return;
        }
        let mut model = tiny().build().unwrap();
        assert!(matches!(model.to_cuda(0, 8192), Err(NetworkError::Cuda(_))));
        assert!(!model.on_device());
    }

    /// Runs with or without a device: the budget is checked before the driver
    /// is touched, so an impossible budget never reaches the hardware.
    #[test]
    fn an_impossible_memory_budget_is_refused_before_any_upload() {
        // Wide enough that value, gradient and both Adam moments do not fit in
        // a one mebibyte budget.
        let mut model = tiny()
            .d_model(64)
            .heads(4, 2, 16)
            .d_ff(256)
            .moe_d_ff(64)
            .build()
            .unwrap();
        assert!(matches!(
            model.to_cuda(0, 1),
            Err(NetworkError::CudaMemoryBudget { .. })
        ));
        assert!(!model.on_device());
    }

    /// The fused attention kernel against the three-kernel path it replaces.
    ///
    /// It only runs on a head dimension of 64 or 128 under reduced precision, which no
    /// other test in this file uses, so without this one it is never executed.
    /// The sequence is 100 tokens: longer than one 64-wide tile, and not a
    /// multiple of it, so the run covers an off-diagonal tile, the masked
    /// diagonal, and a ragged tail.
    ///
    /// The switch that turns the fused path off is per thread, so flipping it
    /// cannot disturb a test running alongside.
    #[test]
    fn fused_attention_matches_the_three_kernel_path_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        // Both masks: the bidirectional kernels walk every key tile and mask
        // only the ragged tail, which is a different loop bound in each kernel.
        // Both head widths the kernels are built for.
        for (bidirectional, head_dim) in [(false, 64), (true, 64), (false, 128), (true, 128)] {
            fused_attention_forward_parity(bidirectional, head_dim);
        }
    }

    fn fused_attention_forward_parity(bidirectional: bool, head_dim: usize) {
        let model = || {
            TransformerLm::builder()
                .vocab_size(32)
                .d_model(128)
                .n_layers(2)
                .heads(2, 1, head_dim)
                .d_ff(64)
                .moe_layers([0usize; 0])
                .max_seq_len(128)
                .optimizer(Optimizer::adam(1e-2))
                .seed(99)
                .mixed_precision(true)
                .bidirectional(bidirectional)
                .build()
                .unwrap()
        };
        let ids: Vec<u32> = (0..100).map(|index| (index * 7 % 32) as u32).collect();

        let (host_logits, _) = model().forward_train(&[&ids[..]]).unwrap();

        let mut fused = model();
        fused.to_cuda(0, 8192).unwrap();
        let (fused_logits, _) = fused.forward_train(&[&ids[..]]).unwrap();

        crate::cuda_flash::OFF_ON_THIS_THREAD.set(true);
        let mut split = model();
        split.to_cuda(0, 8192).unwrap();
        let split_forward = split.forward_train(&[&ids[..]]);
        crate::cuda_flash::OFF_ON_THIS_THREAD.set(false);
        let (split_logits, _) = split_forward.unwrap();

        // Both device paths round their matmul operands to BF16, so neither is
        // the reference and a fixed band between them would only be a band
        // around BF16 epsilon. The FP32 host run is the reference, and the
        // question the fusion has to answer is whether it loses accuracy the
        // path it replaces did not: measured here the split path lands 2.5e-3
        // from the host and the fused path 3.7e-3, on logits whose magnitude is
        // 0.475. A real fault in the tile loop, the mask or the running maximum
        // is off by far more than the factor of two below.
        let error = |logits: &crate::matrix::Matrix| {
            logits
                .data
                .iter()
                .zip(&host_logits.data)
                .map(|(device, host)| (device - host).abs())
                .fold(0.0f32, f32::max)
        };
        let (fused_error, split_error) = (error(&fused_logits), error(&split_logits));
        assert!(
            fused_error <= 2.0 * split_error,
            "bidirectional {bidirectional}, head {head_dim}: the fused path is {fused_error} from the host \
             where the three-kernel path is {split_error}"
        );
        assert!(
            fused_error < 1e-2,
            "bidirectional {bidirectional}, head {head_dim}: both device paths drifted: {fused_error}"
        );
    }

    /// The same comparison for the backward half, which is a separate pair of
    /// kernels: the query gradient is blocked over query tiles, the key and
    /// value gradients over key tiles, and neither rebuilds the score matrix.
    /// A full training step is what puts every gradient into one number.
    #[test]
    fn fused_attention_backward_matches_the_three_kernel_path_or_skips_without_device() {
        if !cuda_or_skip() {
            return;
        }
        for (bidirectional, head_dim) in [(false, 64), (true, 64), (false, 128), (true, 128)] {
            fused_attention_backward_parity(bidirectional, head_dim);
        }
    }

    fn fused_attention_backward_parity(bidirectional: bool, head_dim: usize) {
        let model = || {
            TransformerLm::builder()
                .vocab_size(32)
                .d_model(256)
                .n_layers(2)
                .heads(4, 2, head_dim)
                .d_ff(64)
                .moe_layers([0usize; 0])
                .max_seq_len(128)
                .optimizer(Optimizer::sgd(1.0))
                .seed(99)
                .mixed_precision(true)
                .bidirectional(bidirectional)
                .build()
                .unwrap()
        };
        let ids: Vec<u32> = (0..100).map(|index| (index * 7 % 32) as u32).collect();

        let mut host = model();
        host.train_step(&[&ids[..]]).unwrap();
        let (host_logits, _) = host.forward_train(&[&ids[..]]).unwrap();

        let mut fused = model();
        fused.to_cuda(0, 8192).unwrap();
        fused.train_step(&[&ids[..]]).unwrap();
        let (fused_logits, _) = fused.forward_train(&[&ids[..]]).unwrap();

        crate::cuda_flash::OFF_ON_THIS_THREAD.set(true);
        let mut split = model();
        split.to_cuda(0, 8192).unwrap();
        let stepped = split
            .train_step(&[&ids[..]])
            .and_then(|_| split.forward_train(&[&ids[..]]));
        crate::cuda_flash::OFF_ON_THIS_THREAD.set(false);
        let (split_logits, _) = stepped.unwrap();

        // A wrong gradient moves a parameter the wrong way, and plain gradient
        // descent at a rate of 1 makes that visible in the next forward pass
        // in proportion to the error. Adam would not: it normalizes the step,
        // so a parameter whose true gradient is near zero takes a full step in
        // whichever direction the rounding noise pointed, and both device
        // paths would land a learning rate apart from the host for reasons
        // that have nothing to do with the fusion.
        //
        // The bar is the forward test's: no worse against the FP32 host than
        // the path being replaced. Measured, the fused path runs 1.0 to 1.4
        // times the three-kernel path's error here, the difference being that
        // it takes the softmax row sum from the output gradient and the output
        // rather than from the probabilities it no longer has.
        let error = |logits: &crate::matrix::Matrix| {
            logits
                .data
                .iter()
                .zip(&host_logits.data)
                .map(|(device, host)| (device - host).abs())
                .fold(0.0f32, f32::max)
        };
        let (fused_error, split_error) = (error(&fused_logits), error(&split_logits));
        assert!(
            fused_error <= 2.0 * split_error,
            "bidirectional {bidirectional}, head {head_dim}: the fused path is {fused_error} from the host \
             where the three-kernel path is {split_error}"
        );
        // A second bound, in case both paths break the same way. A full
        // gradient-descent step at a rate of 1 moves logits of this shape by
        // 2.5 to 4.2, and BF16 rounding of the attention matmuls leaves both
        // device paths about 0.04 from the host afterwards.
        assert!(
            fused_error < 0.1,
            "bidirectional {bidirectional}, head {head_dim}: both device paths drifted: {fused_error}"
        );
    }
}

// Opt-in dispatch profiler. Count actual cuBLAS invocations by shape and type on each owner.
#[derive(Default)]
struct GemmProfile(std::collections::BTreeMap<String, usize>);
impl Drop for GemmProfile {
    fn drop(&mut self) {
        for (k, v) in &self.0 {
            eprintln!(
                "gemm,{},{k},{v}",
                std::thread::current().name().unwrap_or("unknown")
            );
        }
    }
}
fn trace_gemm(key: impl FnOnce() -> String) {
    thread_local! {
        static PROFILE:Option<std::cell::RefCell<GemmProfile>>=std::env::var_os("SPARK_GEMM_PROFILE").map(|_|Default::default());
    }
    PROFILE.with(|p| {
        if let Some(stats) = p {
            *stats.borrow_mut().0.entry(key()).or_default() += 1;
        }
    });
}
