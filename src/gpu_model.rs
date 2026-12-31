//! The device-resident training path: a whole decoder layer without a round trip.
//!
//! [`gpu_transformer`](crate::gpu_transformer) accelerates the matmul-bound
//! pieces of the *host* modules, which means every sublayer uploads its input
//! and downloads its output, because the host operation that follows needs the
//! values. This module is the other half: activations live in device buffers
//! from the embedding gather to the logits, and everything between two GEMMs -
//! RMSNorm, RoPE, the causal softmax, SwiGLU, and the MoE router's top-k and
//! gating - is a kernel from [`crate::cuda_training`]'s module.
//!
//! Host traffic per training step is therefore:
//!
//! * token ids up, logits down, `dL/dlogits` up. The loss stays on the host.
//! * the RMSNorm scales up and their gradients down, once per layer per step.
//!   Those weights stay host-resident so that cached decode keeps working.
//! * one `[rows * top_k]` routing table down per MoE layer, and the token lists
//!   back up. cuBLAS takes its GEMM dimensions on the host, so the number of
//!   tokens routed to each expert has to reach the host before the expert GEMMs
//!   can be shaped. This is one small copy per layer, not one per expert.
//!
//! Batching is what makes this pay. Every buffer is `[batch * seq_len, width]`,
//! the per-head attention GEMMs are strided-batched over the sequences, and an
//! expert sees the tokens routed to it from the *whole* batch in one GEMM.

use crate::batch::TokenBatch;
use crate::cuda_training::{cfg, cuda_alloc_err, cuda_err};
use crate::ffn::SwiGlu;
use crate::gpu_transformer::{
    DeviceParam, GpuContext, GroupedProblem, act_lhs_transposed, act_plain, act_rhs_transposed,
    gemm_lhs_transposed, gemm_lhs_transposed_batched, gemm_plain, gemm_plain_batched,
    gemm_rhs_transposed, gemm_rhs_transposed_batched, grouped_gemm,
};
use crate::matrix::Matrix;
use crate::mixer::{Mixer, MixerState};
use crate::moe::MoeLayer;
use crate::network::NetworkError;
use crate::param::{Linear, Lora, Param};
use crate::rope::Rope;
use crate::transformer::TransformerLm;
use crate::transformer_block::{FeedForward, TransformerBlock};
use cudarc::cublas::sys::cublasOperation_t;
use cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, CudaView, CudaViewMut, DevicePtr, DevicePtrMut,
    PushKernelArg,
};
use half::bf16;
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// Every fused kernel, resolved once per device.
pub(crate) struct ModelKernels {
    rmsnorm_forward: CudaFunction,
    rmsnorm_backward: CudaFunction,
    rope: CudaFunction,
    softmax_backward: CudaFunction,
    probs_from_lse: CudaFunction,
    softmax_lse_rows: CudaFunction,
    decode_attention: CudaFunction,
    mask_padding: CudaFunction,
    attention_mask: CudaFunction,
    decode_attention_merge: CudaFunction,
    mla_absorb: CudaFunction,
    mla_decode: CudaFunction,
    mla_decode_merge: CudaFunction,
    store_rows: CudaFunction,
    pub(crate) strided_copy: CudaFunction,
    quantize_q8: CudaFunction,
    quantize_groups_q8: CudaFunction,
    dequantize_groups_q8: CudaFunction,
    dequantize_q8: CudaFunction,
    dequantize_fp8: CudaFunction,
    quantize_e4m3: CudaFunction,
    dequantize_q4: CudaFunction,
    gemv_q8: CudaFunction,
    swiglu_bf16: CudaFunction,
    swiglu_bf16_backward: CudaFunction,
    swiglu_forward: CudaFunction,
    swiglu_backward: CudaFunction,
    swiglu_peak: CudaFunction,
    adaln_modulate: CudaFunction,
    adaln_modulate_backward: CudaFunction,
    gate_residual: CudaFunction,
    gate_residual_backward: CudaFunction,
    softmax_lse: CudaFunction,
    topk_gate: CudaFunction,
    gemv_routed: CudaFunction,
    gemv_routed_q8: CudaFunction,
    gather: CudaFunction,
    gather_scaled: CudaFunction,
    scatter_scaled: CudaFunction,
    scatter: CudaFunction,
    scatter_negated: CudaFunction,
    memory_gate: CudaFunction,
    memory_gate_backward: CudaFunction,
    row_dot: CudaFunction,
    stats: CudaFunction,
    grad_probabilities: CudaFunction,
    aux_grad: CudaFunction,
    grad_logits: CudaFunction,
    add: CudaFunction,
    axpby: CudaFunction,
    cross_entropy: CudaFunction,
    cross_entropy_bf16: CudaFunction,
    pub(crate) to_bf16: CudaFunction,
    pub(crate) from_bf16: CudaFunction,
    accumulate_bf16: CudaFunction,
    cast_act: CudaFunction,
}

impl ModelKernels {
    pub(crate) fn load(module: &Arc<CudaModule>) -> Result<Self, NetworkError> {
        let get = |name: &str| {
            module
                .load_function(name)
                .map_err(cuda_err("CUDA kernel lookup"))
        };
        Ok(Self {
            rmsnorm_forward: get("rmsnorm_fwd")?,
            rmsnorm_backward: get("rmsnorm_bwd")?,
            rope: get("rope_rotate")?,
            softmax_backward: get("attention_softmax_bwd")?,
            probs_from_lse: get("attention_probs_from_lse")?,
            softmax_lse_rows: get("attention_softmax_lse")?,
            decode_attention: get("decode_attention")?,
            mask_padding: get("mask_padding")?,
            attention_mask: get("attention_mask")?,
            decode_attention_merge: get("decode_attention_merge")?,
            mla_absorb: get("mla_absorb")?,
            mla_decode: get("mla_decode")?,
            mla_decode_merge: get("mla_decode_merge")?,
            store_rows: get("store_rows")?,
            strided_copy: get("strided_copy")?,
            quantize_q8: get("quantize_rows_q8")?,
            quantize_groups_q8: get("quantize_groups_q8")?,
            dequantize_groups_q8: get("dequantize_groups_q8")?,
            dequantize_q8: get("dequantize_q8")?,
            dequantize_fp8: get("dequantize_fp8")?,
            quantize_e4m3: get("quantize_rows_e4m3")?,
            dequantize_q4: get("dequantize_q4")?,
            gemv_q8: get("gemv_q8")?,
            swiglu_bf16: get("swiglu_bf16")?,
            swiglu_bf16_backward: get("swiglu_bf16_backward")?,
            swiglu_forward: get("swiglu_fwd")?,
            swiglu_backward: get("swiglu_bwd")?,
            swiglu_peak: get("swiglu_peak")?,
            adaln_modulate: get("adaln_modulate")?,
            adaln_modulate_backward: get("adaln_modulate_bwd")?,
            gate_residual: get("gate_residual_fwd")?,
            gate_residual_backward: get("gate_residual_bwd")?,
            softmax_lse: get("softmax_lse")?,
            topk_gate: get("topk_gate")?,
            gemv_routed: get("gemv_routed")?,
            gemv_routed_q8: get("gemv_routed_q8")?,
            gather: get("gather_rows")?,
            gather_scaled: get("gather_scale_rows")?,
            scatter_scaled: get("scatter_add_scaled")?,
            scatter: get("scatter_add_rows")?,
            scatter_negated: get("scatter_rows_neg")?,
            memory_gate: get("memory_gate")?,
            memory_gate_backward: get("memory_gate_backward")?,
            row_dot: get("row_dot_scatter")?,
            stats: get("moe_stats")?,
            grad_probabilities: get("moe_grad_probs")?,
            aux_grad: get("moe_aux_grad")?,
            grad_logits: get("router_grad_logits")?,
            add: get("add_inplace")?,
            axpby: get("axpby")?,
            cross_entropy: get("ce_loss_grad")?,
            cross_entropy_bf16: get("ce_loss_grad_bf16")?,
            to_bf16: get("to_bf16")?,
            from_bf16: get("from_bf16")?,
            accumulate_bf16: get("accumulate_bf16")?,
            cast_act: get("cast_act")?,
        })
    }
}

/// Everything [`Gpu::flash_attention`] needs to locate one block's queries,
/// keys and values. Self-attention reads all three from one fused projection
/// output; cross-attention reads the keys and values from a second buffer
/// with its own width and length.
#[derive(Clone, Copy)]
pub(crate) struct FlashShape {
    /// Query rows over all sequences, which is also the log-sum-exp stride.
    pub(crate) rows: usize,
    /// Queries per sequence.
    pub(crate) seq_len: usize,
    /// Keys per sequence.
    pub(crate) kv_len: usize,
    pub(crate) sequences: usize,
    pub(crate) heads: usize,
    pub(crate) group: usize,
    pub(crate) qkv_width: usize,
    /// Row stride of the key and value buffer.
    pub(crate) kv_width: usize,
    pub(crate) query_width: usize,
    pub(crate) key_base: usize,
    pub(crate) value_base: usize,
    pub(crate) causal: bool,
}

impl FlashShape {
    fn head_dim(&self) -> usize {
        self.query_width / self.heads
    }
}

/// Which keys self-attention may not read, beyond the causal mask: padding
/// rows, flagged zero in `valid` (row-major over the whole batch), and keys
/// further back than `window` positions (zero for none). A padding row is no
/// key and its own output is zero.
#[derive(Clone, Copy, Default)]
pub(crate) struct FlashMask<'a> {
    pub(crate) valid: Option<&'a CudaSlice<i32>>,
    pub(crate) window: usize,
}

impl FlashMask<'_> {
    fn is_empty(&self) -> bool {
        self.valid.is_none() && self.window == 0
    }
}

/// A null device pointer, for a kernel's optional argument.
const NULL: u64 = 0;

/// Pushes `valid` (or null) and `window`, the last two flash kernel arguments.
fn push_mask<'a>(
    builder: &mut cudarc::driver::LaunchArgs<'a>,
    mask: &FlashMask<'a>,
    window: &'a i32,
) {
    use cudarc::driver::PushKernelArg;
    match mask.valid {
        Some(valid) => builder.arg(valid),
        None => builder.arg(&NULL),
    };
    builder.arg(window);
}

/// RoPE's `cos` and `sin` tables on the device.
///
/// Every layer is built from the same [`Rope`] configuration, so one upload
/// serves the whole model and is kept for the life of the context.
pub(crate) struct DeviceRope {
    cos: CudaSlice<f32>,
    sin: CudaSlice<f32>,
    head_dim: usize,
    max_seq_len: usize,
}

/// What the backward pass over a stack of blocks needs from its forward pass,
/// all of it device-resident.
pub(crate) struct GpuStack {
    rows: usize,
    seq_len: usize,
    sequences: usize,
    valid_tokens: usize,
    valid: CudaSlice<i32>,
    /// One entry per pass, and the block each pass ran: a looped block
    /// (see [`crate::LoopConfig`]) appears once per repetition.
    blocks: Vec<Saved>,
    /// Per pass of a carried chunk, the mixer states it started from, which
    /// a checkpointed pass reads again; `None` otherwise.
    carried: Vec<Option<Vec<MixerState>>>,
    schedule: Vec<usize>,
    /// The loop pass of each schedule entry, which picks a MoE router matrix.
    passes: Vec<usize>,
    /// Per block, a routed layer's expert counts and valid tokens summed over
    /// its passes, which its balance loss gradient reads; empty if dense.
    pooled: Vec<(Vec<usize>, usize)>,
    /// Each routed pass's per-expert share of slots, taken in the forward
    /// pass because a checkpointed layer drops the cache it is read from.
    loads: Vec<Vec<f32>>,
    auxiliary_loss: f32,
    /// A routed loop pass's active rows, which its feed forwards run on alone;
    /// its mixers mask the rest, and a Gated DeltaNet convolution skips them.
    compact: Option<Compact>,
    /// Per pass, the n-gram memory fusion that ran before its block.
    fused: Vec<Option<FusionSaved>>,
}

/// The active rows of a routed loop pass: their indices into the batch, and
/// one valid flag each for the feed forward that runs on them gathered.
struct Compact {
    rows_of: CudaSlice<u32>,
    valid: CudaSlice<i32>,
    /// The active rows, which the feed forwards run on.
    count: usize,
    /// Whether the mixers' valid rows leave holes in a sequence: the exited
    /// rows under [`crate::ExitedRows::Hidden`].
    holes: bool,
    /// The read-only rows under [`crate::ExitedRows::Visible`].
    frozen: Option<Frozen>,
}

/// A pass's read-only rows: every block reads their frozen stream, the pass
/// input, and their gradient goes straight back to it.
struct Frozen {
    rows_of: CudaSlice<u32>,
    /// `-1` a row, the scale that zeroes a row in place.
    minus: CudaSlice<f32>,
    count: usize,
    /// The pass input's rows, gathered.
    hidden: CudaSlice<f32>,
}

impl Frozen {
    /// The `read_only` rows of `hidden`, `None` when there are none.
    fn new(
        gpu: &Gpu<'_>,
        hidden: &CudaSlice<f32>,
        read_only: &[bool],
        width: usize,
    ) -> Result<Option<Self>, NetworkError> {
        let rows_of: Vec<u32> = (0..read_only.len() as u32)
            .filter(|&row| read_only[row as usize])
            .collect();
        if rows_of.is_empty() {
            return Ok(None);
        }
        let frozen_of = gpu.upload_indices(&rows_of)?;
        let mut gathered = gpu.uninit(rows_of.len() * width)?;
        gpu.gather(
            &mut gathered.slice_mut(..),
            &hidden.slice(..),
            &frozen_of,
            rows_of.len(),
            width,
        )?;
        Ok(Some(Self {
            rows_of: frozen_of,
            minus: gpu.upload(&vec![-1.0; rows_of.len()])?,
            count: rows_of.len(),
            hidden: gathered,
        }))
    }

    /// The rows of `data` gathered, and zeroed in `data`.
    fn take(
        &self,
        gpu: &Gpu<'_>,
        data: &mut CudaSlice<f32>,
        width: usize,
    ) -> Result<CudaSlice<f32>, NetworkError> {
        let mut rows = gpu.uninit(self.count * width)?;
        gpu.gather(
            &mut rows.slice_mut(..),
            &data.slice(..),
            &self.rows_of,
            self.count,
            width,
        )?;
        gpu.scatter_scaled(data, &rows, &self.rows_of, &self.minus, self.count, width)?;
        Ok(rows)
    }

    /// The rows of `data` set to the frozen stream.
    fn overwrite(
        &self,
        gpu: &Gpu<'_>,
        data: &mut CudaSlice<f32>,
        width: usize,
    ) -> Result<(), NetworkError> {
        self.take(gpu, data, width)?;
        gpu.scatter(data, &self.hidden, &self.rows_of, self.count, width)
    }
}

/// A micro-batch's n-gram memory rows on the device, uploaded once with a
/// column of ones appended, so each fusion's two projections carry their bias
/// as a last weight column; and the model's fusions in that layout.
struct DeviceMemory {
    rows: CudaSlice<f32>,
    count: usize,
    /// `token_width + 1`.
    width: usize,
    d_model: usize,
    /// The block each fusion sits before.
    before: Vec<usize>,
    fusions: Vec<Arc<FusionWeights>>,
}

/// One fusion's weights: `[W_K | b_K]` and `[W_V | b_V]`, `[d_model, width]`,
/// and the two norm scales with their epsilons.
pub(crate) struct FusionWeights {
    key: CudaSlice<f32>,
    value: CudaSlice<f32>,
    query_norm: CudaSlice<f32>,
    key_norm: CudaSlice<f32>,
    eps: (f32, f32),
}

/// `data`, `cols` wide, with `column` appended as one more column.
fn with_column(data: &[f32], cols: usize, column: &[f32]) -> Vec<f32> {
    let mut result = Vec::with_capacity(data.len() + column.len());
    for (row, &bias) in data.chunks_exact(cols).zip(column) {
        result.extend_from_slice(row);
        result.push(bias);
    }
    result
}

impl DeviceMemory {
    fn new(
        gpu: &Gpu<'_>,
        fusions: &[crate::ngram_memory::MemoryFusion],
        before: &[usize],
        memory: &Matrix,
        d_model: usize,
    ) -> Result<Self, NetworkError> {
        let count = memory.rows;
        let rows = with_column(&memory.data, memory.cols, &vec![1.0; count]);
        let weight = |linear: &Linear, bias: &Param| {
            gpu.upload(&with_column(
                &linear.weight.value.data,
                memory.cols,
                &bias.value.data,
            ))
        };
        let fusions = fusions
            .iter()
            .map(|fusion| {
                crate::gpu_transformer::fp8_weights::fusion(fusion, || {
                    Ok(FusionWeights {
                        key: weight(&fusion.key, &fusion.key_bias)?,
                        value: weight(&fusion.value, &fusion.value_bias)?,
                        query_norm: gpu.upload(&fusion.query_norm.weight.value.data)?,
                        key_norm: gpu.upload(&fusion.key_norm.weight.value.data)?,
                        eps: (fusion.query_norm.eps, fusion.key_norm.eps),
                    })
                })
            })
            .collect::<Result<_, NetworkError>>()?;
        Ok(Self {
            rows: gpu.upload(&rows)?,
            count,
            width: memory.cols + 1,
            d_model,
            before: before.to_vec(),
            fusions,
        })
    }
}

/// What a fusion's backward pass reads again.
struct FusionSaved {
    point: usize,
    hidden: CudaSlice<f32>,
    key: CudaSlice<f32>,
    value: CudaSlice<f32>,
    query_normed: Act,
    query_inverse_rms: CudaSlice<f32>,
    key_normed: Act,
    key_inverse_rms: CudaSlice<f32>,
    gate_slope: CudaSlice<f32>,
    gates: CudaSlice<f32>,
}

/// `dL/dmemory` and each fusion's gradients, summed on the device over a
/// backward pass and read back once by [`MemoryGrads::finish`].
struct MemoryGrads<'m> {
    memory: &'m DeviceMemory,
    rows: CudaSlice<f32>,
    /// Per fusion: key, value, query norm and key norm.
    fusions: Vec<[CudaSlice<f32>; 4]>,
}

impl<'m> MemoryGrads<'m> {
    fn new(gpu: &Gpu<'_>, memory: &'m DeviceMemory) -> Result<Self, NetworkError> {
        let (d_model, width) = (memory.d_model, memory.width);
        let fusions = (0..memory.fusions.len())
            .map(|_| {
                Ok([
                    gpu.zeros(d_model * width)?,
                    gpu.zeros(d_model * width)?,
                    gpu.zeros(d_model)?,
                    gpu.zeros(d_model)?,
                ])
            })
            .collect::<Result<_, NetworkError>>()?;
        Ok(Self {
            memory,
            rows: gpu.zeros(memory.count * width)?,
            fusions,
        })
    }

    /// Adds the fusion gradients to their host parameters and returns
    /// `dL/dmemory`, the ones column dropped.
    fn finish(
        self,
        gpu: &Gpu<'_>,
        fusions: &mut [crate::ngram_memory::MemoryFusion],
    ) -> Result<Matrix, NetworkError> {
        let width = self.memory.width;
        // Add the packed gradients directly, without allocating a dense
        // matrix and bias vector for each projection.
        for (fusion, grads) in fusions.iter_mut().zip(&self.fusions) {
            for (linear, bias, source) in [
                (&mut fusion.key, &mut fusion.key_bias, &grads[0]),
                (&mut fusion.value, &mut fusion.value_bias, &grads[1]),
            ] {
                let values = gpu.download(source)?;
                if !linear.weight.is_frozen() {
                    for (dst, src) in linear
                        .weight
                        .grad
                        .data
                        .chunks_exact_mut(width - 1)
                        .zip(values.chunks_exact(width))
                    {
                        for (g, x) in dst.iter_mut().zip(src) {
                            *g += x;
                        }
                    }
                }
                if !bias.is_frozen() {
                    for (g, src) in bias.grad.data.iter_mut().zip(values.chunks_exact(width)) {
                        *g += src[width - 1];
                    }
                }
            }
            for (norm, source) in [
                (&mut fusion.query_norm.weight, &grads[2]),
                (&mut fusion.key_norm.weight, &grads[3]),
            ] {
                if !norm.is_frozen() {
                    Gpu::accumulate_host_grad(norm, &gpu.download(source)?);
                }
            }
        }
        let mut grad = Vec::with_capacity(self.memory.count * (width - 1));
        for row in gpu.download(&self.rows)?.chunks_exact(width) {
            grad.extend_from_slice(&row[..width - 1]);
        }
        Ok(Matrix::from_vec(self.memory.count, width - 1, grad))
    }
}

/// The host's `MemoryFusion::forward` on the device: `h + a * (W_V m + b_V)`
/// with `a = gate(<norm_q(h), norm_k(W_K m + b_K)> / sqrt(d_model))`.
fn fuse_forward(
    gpu: &Gpu<'_>,
    memory: &DeviceMemory,
    point: usize,
    hidden: CudaSlice<f32>,
) -> Result<(CudaSlice<f32>, FusionSaved), NetworkError> {
    let weights = &memory.fusions[point];
    let (rows, d_model, width) = (memory.count, memory.d_model, memory.width);
    let project = |weight: &CudaSlice<f32>| -> Result<CudaSlice<f32>, NetworkError> {
        let mut out = gpu.uninit(rows * d_model)?;
        gemm_rhs_transposed(
            gpu.context,
            &memory.rows,
            width,
            weight,
            width,
            &mut out,
            d_model,
            rows,
            d_model,
            width,
            1.0f32,
            0.0f32,
        )?;
        Ok(out)
    };
    let norm = |input: &CudaSlice<f32>, weight: &CudaSlice<f32>, eps: f32| {
        let (normed, inverse, _) =
            gpu.rmsnorm(input, &weight.as_view(), rows, d_model, eps, false, false)?;
        Ok::<_, NetworkError>((normed, inverse))
    };
    let key = project(&weights.key)?;
    let value = project(&weights.value)?;
    let (query_normed, query_inverse_rms) = norm(&hidden, &weights.query_norm, weights.eps.0)?;
    let (key_normed, key_inverse_rms) = norm(&key, &weights.key_norm, weights.eps.1)?;
    let mut gates = gpu.uninit(rows)?;
    let mut gate_slope = gpu.uninit(rows)?;
    let mut output = gpu.uninit(rows * d_model)?;
    unsafe {
        gpu.context
            .stream
            .launch_builder(&gpu.context.model.memory_gate)
            .arg(&mut output)
            .arg(&mut gates)
            .arg(&mut gate_slope)
            .arg(&hidden)
            .arg(&value)
            .arg(&query_normed.wide())
            .arg(&key_normed.wide())
            .arg(&(rows as i32))
            .arg(&(d_model as i32))
            .arg(&(1.0 / (d_model as f32).sqrt()))
            .launch(warp_per_row_grid(rows))
            .map_err(cuda_err("memory gate"))?;
    }
    Ok((
        output,
        FusionSaved {
            point,
            hidden,
            key,
            value,
            query_normed,
            query_inverse_rms,
            key_normed,
            key_inverse_rms,
            gate_slope,
            gates,
        },
    ))
}

/// The host's `MemoryFusion::backward` on the device: sums the fusion's
/// gradients and `dL/dmemory` into `grads`, returns `dL/dhidden` and, when
/// `operand` asks, its operand copy for the block below.
fn fuse_backward(
    gpu: &Gpu<'_>,
    grads: &mut MemoryGrads<'_>,
    saved: &FusionSaved,
    grad_output: &CudaSlice<f32>,
    operand: Option<bool>,
) -> Result<(CudaSlice<f32>, Option<Act>), NetworkError> {
    let MemoryGrads {
        memory,
        rows: grad_rows,
        fusions,
    } = grads;
    let weights = &memory.fusions[saved.point];
    let [
        grad_key_weight,
        grad_value_weight,
        grad_query_norm,
        grad_key_norm,
    ] = &mut fusions[saved.point];
    let (rows, d_model, width) = (memory.count, memory.d_model, memory.width);
    let mut grad_value = gpu.uninit(rows * d_model)?;
    let mut grad_query_normed = gpu.uninit(rows * d_model)?;
    let mut grad_key_normed = gpu.uninit(rows * d_model)?;
    unsafe {
        gpu.context
            .stream
            .launch_builder(&gpu.context.model.memory_gate_backward)
            .arg(&mut grad_value)
            .arg(&mut grad_query_normed)
            .arg(&mut grad_key_normed)
            .arg(grad_output)
            .arg(&saved.value)
            .arg(&saved.query_normed.wide())
            .arg(&saved.key_normed.wide())
            .arg(&saved.gates)
            .arg(&saved.gate_slope)
            .arg(&(rows as i32))
            .arg(&(d_model as i32))
            .arg(&(1.0 / (d_model as f32).sqrt()))
            .launch(warp_per_row_grid(rows))
            .map_err(cuda_err("memory gate backward"))?;
    }
    let (grad_hidden, grad_hidden_act) = gpu.rmsnorm_backward(
        &saved.hidden,
        &grad_query_normed,
        &weights.query_norm,
        &saved.query_inverse_rms,
        &mut grad_query_norm.slice_mut(..),
        grad_output,
        true,
        operand,
        rows,
        d_model,
    )?;
    let (grad_key, _) = gpu.rmsnorm_backward(
        &saved.key,
        &grad_key_normed,
        &weights.key_norm,
        &saved.key_inverse_rms,
        &mut grad_key_norm.slice_mut(..),
        &grad_key_normed,
        false,
        None,
        rows,
        d_model,
    )?;
    // `dW += dL/dout^T m` and `dL/dm += dL/dout W`, the bias in the last column.
    for (grad, weight, grad_weight) in [
        (&grad_value, &weights.value, grad_value_weight),
        (&grad_key, &weights.key, grad_key_weight),
    ] {
        gemm_lhs_transposed(
            gpu.context,
            grad,
            d_model,
            &memory.rows,
            width,
            grad_weight,
            width,
            rows,
            d_model,
            width,
            1.0f32,
            1.0f32,
        )?;
        gemm_plain(
            gpu.context,
            grad,
            d_model,
            weight,
            width,
            grad_rows,
            width,
            rows,
            width,
            d_model,
            1.0f32,
            1.0f32,
        )?;
    }
    Ok((grad_hidden, grad_hidden_act))
}

/// A depth-routed model's forward ahead of its coda, which is
/// [`GpuCache::stack`].
struct Routed {
    prelude: GpuStack,
    passes: Vec<DevicePass>,
    /// `0..rows`, the identity row map of the gate kernels.
    rows_of: CudaSlice<u32>,
}

/// One routed loop pass as the device forward ran it.
struct DevicePass {
    /// The loop blocks over the active rows; none when no token took it.
    stack: Option<GpuStack>,
    input: CudaSlice<f32>,
    output: Option<CudaSlice<f32>>,
    router: CudaSlice<f32>,
    /// `g` on the active rows, zero elsewhere.
    scale: CudaSlice<f32>,
    active: Vec<bool>,
    gates: Vec<f32>,
    aux_grad: Vec<f32>,
    quantile: Option<f32>,
}

/// What the forward pass keeps of a block: everything, or only the input it
/// recomputes the rest from (see [`crate::TransformerBuilder::checkpoint`]).
/// Unboxed for the same reason as [`FfnCache`].
#[allow(clippy::large_enum_variant)]
enum Saved {
    Cache(BlockCache),
    Input(CudaSlice<f32>),
}

impl std::fmt::Debug for GpuStack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuStack")
            .field("rows", &self.rows)
            .field("seq_len", &self.seq_len)
            .finish()
    }
}

/// What [`backward`] needs from [`forward`]: the block stack's cache, plus the
/// token ids and the final norm around it.
pub(crate) struct GpuCache {
    stack: GpuStack,
    ids: CudaSlice<u32>,
    final_input: CudaSlice<f32>,
    final_inverse_rms: CudaSlice<f32>,
    final_weight: CudaSlice<f32>,
    final_output: Act,
    routed: Option<Routed>,
    /// Whether this forward trains depth routing, which moves the thresholds.
    depth_training: bool,
    memory: Option<DeviceMemory>,
}

impl std::fmt::Debug for GpuCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.stack.fmt(f)
    }
}

impl GpuCache {
    pub(crate) fn auxiliary_loss(&self) -> f32 {
        self.stack.auxiliary_loss
    }

    pub(crate) fn expert_loads(&self) -> Vec<Vec<f32>> {
        self.stack.loads.clone()
    }

    /// The tokens that took each routed loop pass, as the host's
    /// `TransformerCache::depth_active`.
    pub(crate) fn depth_active(&self) -> Vec<&[bool]> {
        self.routed
            .iter()
            .flat_map(|routed| &routed.passes)
            .map(|pass| pass.active.as_slice())
            .collect()
    }

    /// Each routed pass's batch quantile when this forward trains them.
    pub(crate) fn depth_quantiles(&self) -> Option<Vec<Option<f32>>> {
        let routed = self.routed.as_ref().filter(|_| self.depth_training)?;
        Some(routed.passes.iter().map(|pass| pass.quantile).collect())
    }
}

/// A GEMM operand, held as untyped device bytes.
///
/// Every activation in a transformer block is read by exactly one thing: a
/// GEMM that, with reduced precision on, would have rounded it to BF16 inside
/// the tensor cores anyway. Storing it BF16 in the first place halves the
/// traffic and, more importantly, changes which cuBLAS kernel runs: BF16
/// operands land on `s16816 ... align8`, twice the `k` per tensor-core
/// instruction of the `s1688 ... align4` kernel FP32 operands get.
///
/// Casting the operands per call does not pay - measured at 0.65x to 0.91x by
/// `examples/gemm_probe.rs` - so the kernel that *produces* an activation has
/// to write it narrow. That is what the `narrow` flag threaded through
/// `rmsnorm_fwd`, `swiglu_fwd`, `swiglu_bwd` and `flash_attention_fwd` is for.
///
/// One byte buffer serves both precisions because a kernel launch only ever
/// passes a device pointer, and cuBLAS takes the element type as a runtime
/// argument. Buffers that a plain FP32 kernel still writes - the routed
/// feed-forward's router input - are held wide and read back through
/// [`Act::wide`].
pub(crate) struct Act {
    bytes: CudaSlice<u8>,
    narrow: bool,
    len: usize,
    /// Set on an int8 weight from [`Gpu::decode_pack`]: `bytes` then holds one
    /// `i8` per weight and this one scale per row.
    scales: Option<CudaSlice<f32>>,
    /// Columns one scale covers when `scales` holds several a row (a weight
    /// from [`Gpu::quantized_grouped`]); 0 for one scale a row. Only the
    /// dequantizing path reads a grouped weight.
    group: usize,
    /// Set on a weight from [`Gpu::fp8`]: `bytes` holds one E4M3 value per
    /// weight and `scales` one scale per row.
    fp8: bool,
}

impl Act {
    pub(crate) fn element(narrow: bool) -> usize {
        if narrow { 2 } else { 4 }
    }

    pub(crate) fn is_narrow(&self) -> bool {
        self.narrow
    }

    pub(crate) fn flag(&self) -> i32 {
        i32::from(self.narrow)
    }

    /// The operand starting at element `offset`, which is how a routed layer
    /// hands cuBLAS one expert's slice of a grouped buffer.
    pub(crate) fn at(&self, offset: usize) -> CudaView<'_, u8> {
        self.bytes.slice(offset * Act::element(self.narrow)..)
    }

    pub(crate) fn all(&self) -> CudaView<'_, u8> {
        self.bytes.slice(..)
    }

    /// An int8 weight's bytes, scales and columns a scale (0: one a row).
    pub(crate) fn int8(&self) -> Option<(&CudaSlice<u8>, &CudaSlice<f32>, usize)> {
        match &self.scales {
            Some(scales) if !self.fp8 => Some((&self.bytes, scales, self.group)),
            _ => None,
        }
    }

    /// The same bytes as FP32, for the kernels that never learned to narrow.
    ///
    /// Only sound on a wide buffer, which is why every caller is on the routed
    /// path, where [`Gpu::act`] is asked for `narrow = false`.
    pub(crate) fn wide(&self) -> CudaView<'_, f32> {
        debug_assert!(!self.narrow, "a narrow activation is not FP32");
        unsafe { self.bytes.transmute::<f32>(self.len) }
            .expect("a device allocation is aligned for FP32")
    }

    pub(crate) fn wide_mut(&mut self) -> CudaViewMut<'_, f32> {
        debug_assert!(!self.narrow, "a narrow activation is not FP32");
        unsafe { self.bytes.transmute_mut::<f32>(self.len) }
            .expect("a device allocation is aligned for FP32")
    }

    /// The destination argument of the kernel that writes this buffer.
    pub(crate) fn destination(&mut self) -> &mut CudaSlice<u8> {
        &mut self.bytes
    }
}

struct BlockCache {
    input: CudaSlice<f32>,
    attention_weight: CudaSlice<f32>,
    attention_inverse_rms: CudaSlice<f32>,
    attention_normed: Act,
    mixer: MixerCache,
    residual: CudaSlice<f32>,
    feed_forward_weight: CudaSlice<f32>,
    feed_forward_inverse_rms: CudaSlice<f32>,
    feed_forward_normed: Act,
    feed_forward: FfnCache,
}

/// What a mixer's backward pass reads again, one variant per mixer kind.
/// Attention stays unboxed for the reason [`FfnCache`] gives.
#[allow(clippy::large_enum_variant)]
enum MixerCache {
    Attention(AttentionCache),
    GatedDelta(Box<GatedDeltaCache>),
    Mla(Box<crate::gpu_mla::MlaDeviceCache>),
}

impl MixerCache {
    /// Whether the gradient this mixer's backward pass reads is narrow.
    fn grad_narrow(&self) -> bool {
        match self {
            Self::Attention(cache) => cache.merged.is_narrow(),
            Self::GatedDelta(_) => false,
            Self::Mla(cache) => cache.merged.is_narrow(),
        }
    }
}

struct AttentionCache {
    /// Query, key and value in one buffer, three slices of every row, because
    /// they are produced by one GEMM against the three weights packed together.
    /// Narrow whenever the fused attention kernels run, because they are the
    /// only readers and they rounded it to BF16 on every tile load anyway.
    qkv: Act,
    /// Those three weights packed, which the input gradient reads again in the
    /// backward pass.
    qkv_weights: Arc<Act>,
    /// The per-query log-sum-exp of the attention scores, which is all the
    /// backward pass needs of a probability matrix that never existed.
    log_sum_exp: CudaSlice<f32>,
    merged: Act,
    /// The attention output projection, narrowed to match `merged`.
    output_weight: Arc<Act>,
    /// Set on a carried chunk, whose `qkv` and `log_sum_exp` then cover the
    /// joined rows and `merged` the chunk's own.
    joined: Option<Joined>,
}

struct GatedDeltaCache {
    weights: Option<Arc<crate::gpu_gated_delta::DeviceGatedDelta>>,
    acts: crate::gpu_gated_delta::GatedDeltaActivations,
}

/// Only the opt-in compact FFN rounds gate/up and the down input
/// gradient to BF16. Bind the CUDA reader and cuBLAS output to one type.
pub(crate) trait GateValue: cudarc::driver::DeviceRepr + Sized {
    const NARROW: bool;
    fn allocate(gpu: &Gpu<'_>, len: usize) -> Result<CudaSlice<Self>, NetworkError>;
}
impl GateValue for f32 {
    const NARROW: bool = false;
    fn allocate(gpu: &Gpu<'_>, len: usize) -> Result<CudaSlice<Self>, NetworkError> {
        gpu.uninit(len)
    }
}
impl GateValue for bf16 {
    const NARROW: bool = true;
    fn allocate(gpu: &Gpu<'_>, len: usize) -> Result<CudaSlice<Self>, NetworkError> {
        gpu.uninit_bf16(len)
    }
}
enum GateUp {
    Full(CudaSlice<f32>),
    Compact(CudaSlice<bf16>, CudaSlice<u32>),
    Bf16(Act),
}

/// The three buffers a SwiGLU backward pass cannot recover from its output.
pub(crate) struct SwiGluCache {
    /// Gate and up in one buffer, two halves of every row, because they are
    /// produced by one GEMM at twice the width.
    gate_up: GateUp,
    pub(crate) hidden: Act,
    /// The gate and up weights concatenated, which the input gradient reads
    /// again in the backward pass.
    pub(crate) weights: Arc<Act>,
    /// The down projection, narrowed to match `hidden`. A routed layer has one
    /// per expert and keeps them in the parameters instead, so this is `None`
    /// there.
    pub(crate) down: Option<Arc<Act>>,
}

/// The normed activations, the inverse RMS of each row that the backward pass
/// needs, and the optional FP32 duplicate of the input.
type NormOutput = (Act, CudaSlice<f32>, Option<CudaSlice<f32>>);

/// The dense variant stays unboxed despite being the larger of the two: a
/// cache is built for every layer of every step, and 272 bytes of stack beats
/// an allocation on that path. The routed variant is boxed because it is
/// larger again by an order of magnitude.
#[allow(clippy::large_enum_variant)]
enum FfnCache {
    Dense(SwiGluCache),
    Moe(Box<MoeGpuCache>),
}

struct MoeGpuCache {
    probabilities: CudaSlice<f32>,
    log_sum_exp: CudaSlice<f32>,
    expert_of: CudaSlice<i32>,
    /// One entry per routed token slot, grouped by expert: the token it came
    /// from, the flat assignment slot, and the gate it was scaled by.
    token_of: CudaSlice<u32>,
    slot_of: CudaSlice<u32>,
    gates: CudaSlice<f32>,
    /// Where each expert's group starts in those buffers, and how long it is.
    offsets: Vec<usize>,
    counts: Vec<usize>,
    routed: usize,
    /// The loop pass, and the router probability summed over valid tokens
    /// per expert, which the pooled balance loss reads.
    pass: usize,
    mass: Vec<f32>,
    input: Act,
    expert: SwiGluCache,
    output: CudaSlice<f32>,
    shared: Option<SwiGluCache>,
}

/// A borrowed device, plus the kernel launches, so the model code below reads
/// as a sequence of operations rather than a sequence of `unsafe` blocks.
pub(crate) struct Gpu<'a> {
    pub(crate) context: &'a Arc<GpuContext>,
}

impl Gpu<'_> {
    pub(crate) fn zeros(&self, len: usize) -> Result<CudaSlice<f32>, NetworkError> {
        self.context
            .stream
            .alloc_zeros::<f32>(len.max(1))
            .map_err(cuda_alloc_err("device allocation", len.max(1) * 4))
    }

    /// An allocation whose contents are whatever the driver last left there.
    ///
    /// Only for a buffer the very next operation overwrites completely: a GEMM
    /// with `beta = 0`, or a kernel that writes every element. The zeroing
    /// `zeros` does is a full-bandwidth pass over the buffer, which on the
    /// chunked LM head alone cost more than every memcpy in a step combined.
    pub(crate) fn uninit(&self, len: usize) -> Result<CudaSlice<f32>, NetworkError> {
        #[cfg(test)]
        if POISON_UNINIT.get() {
            return self.upload(&vec![f32::NAN; len.max(1)]);
        }
        unsafe { self.context.stream.alloc::<f32>(len.max(1)) }
            .map_err(cuda_alloc_err("device allocation", len.max(1) * 4))
    }

    /// [`Gpu::uninit`] for a BF16 buffer.
    pub(crate) fn uninit_bf16(&self, len: usize) -> Result<CudaSlice<bf16>, NetworkError> {
        unsafe { self.context.stream.alloc::<bf16>(len.max(1)) }
            .map_err(cuda_alloc_err("device allocation", len.max(1) * 2))
    }

    /// [`Gpu::uninit`] for a GEMM operand of `len` elements, which the very
    /// next kernel writes in full.
    pub(crate) fn act(&self, len: usize, narrow: bool) -> Result<Act, NetworkError> {
        let bytes = unsafe {
            self.context
                .stream
                .alloc::<u8>(len.max(1) * Act::element(narrow))
        }
        .map_err(cuda_alloc_err(
            "device allocation",
            len.max(1) * Act::element(narrow),
        ))?;
        Ok(Act {
            bytes,
            narrow,
            len,
            scales: None,
            group: 0,
            fp8: false,
        })
    }

    /// `dst[..n] = src[..n]`, narrowed on the way if `narrow`.
    ///
    /// For a buffer a GEMM or an FP32-only kernel produced and a GEMM has to
    /// read: the weights, and the gradients the RoPE backward pass rotates in
    /// place before anything multiplies by them.
    pub(crate) fn cast_into(
        &self,
        dst: &mut CudaViewMut<'_, u8>,
        src: &CudaView<'_, f32>,
        n: usize,
        narrow: bool,
    ) -> Result<(), NetworkError> {
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.cast_act)
                .arg(dst)
                .arg(src)
                .arg(&(n as i32))
                .arg(&i32::from(narrow))
                .launch(cfg(if narrow && n.is_multiple_of(4) {
                    n / 4
                } else {
                    n
                }))
                .map_err(cuda_err("activation cast kernel"))?;
        }
        Ok(())
    }

    /// [`Gpu::cast_into`] into a fresh operand.
    pub(crate) fn narrowed(
        &self,
        src: &CudaView<'_, f32>,
        len: usize,
        narrow: bool,
    ) -> Result<Act, NetworkError> {
        let mut act = self.act(len, narrow)?;
        let mut dst = act.bytes.slice_mut(..);
        self.cast_into(&mut dst, src, len, narrow)?;
        Ok(act)
    }

    /// `dst[..n] = bf16(src[..n])`, rounded to nearest even.
    pub(crate) fn cast_to_bf16(
        &self,
        dst: &mut CudaSlice<bf16>,
        src: &CudaView<'_, f32>,
        n: usize,
    ) -> Result<(), NetworkError> {
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.to_bf16)
                .arg(dst)
                .arg(src)
                .arg(&(n as i32))
                .launch(cfg(n))
                .map_err(cuda_err("BF16 cast kernel"))?;
        }
        Ok(())
    }

    /// An FP32 copy of `act`'s first `len` elements, widened if it is
    /// narrow, for the FP32-only Gated DeltaNet kernels.
    pub(crate) fn widened(&self, act: &Act, len: usize) -> Result<CudaSlice<f32>, NetworkError> {
        if !act.is_narrow() {
            return self
                .context
                .stream
                .clone_dtod(&act.wide())
                .map_err(cuda_err("device copy"));
        }
        let mut out = self.uninit(len)?;
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.from_bf16)
                .arg(&mut out)
                .arg(&act.all())
                .arg(&(len as i32))
                .launch(cfg(len))
                .map_err(cuda_err("BF16 widening kernel"))?;
        }
        Ok(out)
    }

    /// `dst[..n] = f32(src[..n])`, which is exact.
    pub(crate) fn cast_from_bf16(
        &self,
        dst: &mut CudaViewMut<'_, f32>,
        src: &CudaSlice<bf16>,
        n: usize,
    ) -> Result<(), NetworkError> {
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.from_bf16)
                .arg(dst)
                .arg(src)
                .arg(&(n as i32))
                .launch(cfg(n))
                .map_err(cuda_err("BF16 widening kernel"))?;
        }
        Ok(())
    }

    /// `acc[..n] += f32(src[..n])`, the FP32 half of a BF16 gradient GEMM.
    pub(crate) fn accumulate_bf16(
        &self,
        acc: &mut CudaSlice<f32>,
        src: &CudaSlice<bf16>,
        n: usize,
    ) -> Result<(), NetworkError> {
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.accumulate_bf16)
                .arg(acc)
                .arg(src)
                .arg(&(n as i32))
                .launch(cfg(n))
                .map_err(cuda_err("BF16 accumulate kernel"))?;
        }
        Ok(())
    }

    pub(crate) fn upload(&self, data: &[f32]) -> Result<CudaSlice<f32>, NetworkError> {
        self.context.stream.clone_htod(data).map_err(cuda_alloc_err(
            "host to device copy",
            std::mem::size_of_val(data),
        ))
    }

    pub(crate) fn upload_indices(&self, data: &[u32]) -> Result<CudaSlice<u32>, NetworkError> {
        self.context.stream.clone_htod(data).map_err(cuda_alloc_err(
            "host to device copy",
            std::mem::size_of_val(data),
        ))
    }

    pub(crate) fn upload_flags(&self, data: &[i32]) -> Result<CudaSlice<i32>, NetworkError> {
        self.context.stream.clone_htod(data).map_err(cuda_alloc_err(
            "host to device copy",
            std::mem::size_of_val(data),
        ))
    }

    pub(crate) fn download(&self, source: &CudaSlice<f32>) -> Result<Vec<f32>, NetworkError> {
        self.context
            .stream
            .clone_dtoh(source)
            .map_err(cuda_err("device to host copy"))
    }

    /// [`Gpu::download`] for a wide activation, which is what the kernel tests
    /// compare against the host path.
    #[cfg(test)]
    pub(crate) fn download_act(&self, source: &Act) -> Result<Vec<f32>, NetworkError> {
        if !source.is_narrow() {
            return self
                .context
                .stream
                .clone_dtoh(&source.wide())
                .map_err(cuda_err("device to host copy"));
        }
        let bytes = self
            .context
            .stream
            .clone_dtoh(&source.all())
            .map_err(cuda_err("device to host copy"))?;
        Ok(bytes
            .chunks_exact(2)
            .map(|half| f32::from_bits(u32::from(u16::from_le_bytes([half[0], half[1]])) << 16))
            .collect())
    }

    pub(crate) fn upload_signed(&self, data: &[i32]) -> Result<CudaSlice<i32>, NetworkError> {
        self.context.stream.clone_htod(data).map_err(cuda_alloc_err(
            "host to device copy",
            std::mem::size_of_val(data),
        ))
    }

    pub(crate) fn download_signed(
        &self,
        source: &CudaSlice<i32>,
    ) -> Result<Vec<i32>, NetworkError> {
        self.context
            .stream
            .clone_dtoh(source)
            .map_err(cuda_err("device to host copy"))
    }

    /// `[rows, width]` back into a host matrix.
    pub(crate) fn matrix(
        &self,
        source: &CudaSlice<f32>,
        rows: usize,
        width: usize,
    ) -> Result<Matrix, NetworkError> {
        let mut matrix = Matrix::new(rows, width);
        self.context
            .stream
            .memcpy_dtoh(source, &mut matrix.data)
            .map_err(cuda_err("device to host copy"))?;
        Ok(matrix)
    }

    /// Adds one slice of a downloaded scale-gradient block into a host
    /// parameter's gradient.
    ///
    /// The RMSNorm scales are the only weights the device path does not own,
    /// so this is the one place a gradient crosses back in the plain
    /// (unnegated) convention. The whole backward pass writes its scale
    /// gradients into a single device buffer and downloads it once, because a
    /// download in the middle of the pass drains the stream: thirteen of them
    /// left the device idle for about 20 ms of every step.
    pub(crate) fn accumulate_host_grad(param: &mut Param, values: &[f32]) {
        for (slot, value) in param.grad.data.iter_mut().zip(values) {
            *slot += value;
        }
    }

    pub(crate) fn rope_tables(&self, rope: &Rope) -> Result<Arc<DeviceRope>, NetworkError> {
        let mut slot = self
            .context
            .rope
            .lock()
            .map_err(|_| NetworkError::Cuda("the rope table lock was poisoned".into()))?;
        if let Some(tables) = slot.as_ref()
            && tables.head_dim == rope.head_dim()
            && tables.max_seq_len == rope.max_seq_len()
        {
            return Ok(tables.clone());
        }
        let tables = Arc::new(DeviceRope {
            cos: self.upload(rope.cos())?,
            sin: self.upload(rope.sin())?,
            head_dim: rope.head_dim(),
            max_seq_len: rope.max_seq_len(),
        });
        *slot = Some(tables.clone());
        Ok(tables)
    }

    /// `out[rows, weight.rows] = x . weight^T`.
    pub(crate) fn linear<X: DevicePtr<f32>>(
        &self,
        weight: &DeviceParam,
        x: &X,
        rows: usize,
    ) -> Result<CudaSlice<f32>, NetworkError> {
        let mut out = self.uninit(rows * weight.rows())?;
        gemm_rhs_transposed(
            self.context,
            x,
            weight.cols(),
            weight.value(),
            weight.cols(),
            &mut out,
            weight.rows(),
            rows,
            weight.rows(),
            weight.cols(),
            1.0,
            0.0,
        )?;
        Ok(out)
    }

    /// `out = grad_output . weight + beta * out`, the input-gradient half of a
    /// linear layer.
    pub(crate) fn linear_backward_input<G: DevicePtr<f32>, O: DevicePtrMut<f32>>(
        &self,
        weight: &DeviceParam,
        grad_output: &G,
        out: &mut O,
        rows: usize,
        beta: f32,
    ) -> Result<(), NetworkError> {
        gemm_plain(
            self.context,
            grad_output,
            weight.rows(),
            weight.value(),
            weight.cols(),
            out,
            weight.cols(),
            rows,
            weight.cols(),
            weight.rows(),
            1.0,
            beta,
        )
    }

    /// `negated_grad -= grad_output^T . input`, which is the device gradient
    /// convention the shared optimizer kernels expect.
    pub(crate) fn accumulate_weight_grad<G: DevicePtr<f32>, X: DevicePtr<f32>>(
        &self,
        weight: &mut DeviceParam,
        grad_output: &G,
        input: &X,
        rows: usize,
    ) -> Result<(), NetworkError> {
        if weight.is_frozen() {
            return Ok(());
        }
        let (units, cols) = (weight.rows(), weight.cols());
        let beta = weight.grad_beta();
        gemm_lhs_transposed(
            self.context,
            grad_output,
            units,
            input,
            cols,
            weight.negated_grad_mut(),
            cols,
            rows,
            units,
            cols,
            -1.0,
            beta,
        )
    }

    /// `copy` asks for an FP32 duplicate of `input` alongside the normed
    /// output. The residual branch below a norm wants one, because its
    /// projection accumulates over the block input with `beta = 1`; this kernel
    /// has the row in registers already, so it is a store rather than a pass.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rmsnorm(
        &self,
        input: &CudaSlice<f32>,
        weight: &CudaView<'_, f32>,
        rows: usize,
        cols: usize,
        eps: f32,
        narrow: bool,
        copy: bool,
    ) -> Result<NormOutput, NetworkError> {
        let mut out = self.act(rows * cols, narrow)?;
        let mut inverse = self.uninit(rows)?;
        // A one-element stand-in keeps the launch arguments uniform when no
        // duplicate is asked for; `do_copy` is what decides whether it is written.
        let mut duplicate = self.uninit(if copy { rows * cols } else { 1 })?;
        let do_copy = i32::from(copy);
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.rmsnorm_forward)
                .arg(out.destination())
                .arg(&mut inverse)
                .arg(input)
                .arg(weight)
                .arg(&(rows as i32))
                .arg(&(cols as i32))
                .arg(&eps)
                .arg(&i32::from(narrow))
                .arg(&mut duplicate)
                .arg(&do_copy)
                .launch(row_grid(rows))
                .map_err(cuda_err("RMSNorm kernel"))?;
        }
        Ok((out, inverse, copy.then_some(duplicate)))
    }

    /// Returns `dL/dinput` and accumulates the scale gradient on the device.
    #[allow(clippy::too_many_arguments)]
    /// `residual`, when `add_residual` is set, is added into the input
    /// gradient: a residual branch's upstream gradient passes through here
    /// instead of costing a separate pass over the whole activation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rmsnorm_backward(
        &self,
        input: &CudaSlice<f32>,
        grad_output: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        inverse: &CudaSlice<f32>,
        grad_weight: &mut CudaViewMut<'_, f32>,
        residual: &CudaSlice<f32>,
        add_residual: bool,
        copy: Option<bool>,
        rows: usize,
        cols: usize,
    ) -> Result<(CudaSlice<f32>, Option<Act>), NetworkError> {
        let mut grad_input = self.uninit(rows * cols)?;
        let add_residual = i32::from(add_residual);
        let copy_mode = copy.map_or(0, |narrow| 1 + i32::from(narrow));
        // A one-byte stand-in keeps the launch arguments uniform when no copy
        // is asked for; `copy_mode` is what decides whether it is written.
        let mut copy = self.act(copy.map_or(1, |_| rows * cols), copy.unwrap_or(false))?;
        // The 1280-wide path holds its five partial gradients per thread
        // in registers. Keep enough blocks for the short fragment case.
        let (blocks, smem) = if cols == 1280 {
            (rows.div_ceil(4).max(128).min(rows), None)
        } else {
            (rows, rmsnorm_smem(cols))
        };
        let mut config = row_grid(blocks);
        config.shared_mem_bytes = smem.unwrap_or(0);
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.rmsnorm_backward)
                .arg(&mut grad_input)
                .arg(grad_weight)
                .arg(input)
                .arg(grad_output)
                .arg(weight)
                .arg(inverse)
                .arg(&(rows as i32))
                .arg(&(cols as i32))
                .arg(&(i32::from(smem.is_some())))
                .arg(residual)
                .arg(&add_residual)
                .arg(&mut copy.bytes)
                .arg(&copy_mode)
                .launch(config)
                .map_err(cuda_err("RMSNorm backward kernel"))?;
        }
        Ok((grad_input, (copy_mode != 0).then_some(copy)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rope(
        &self,
        tensor: &mut Act,
        tables: &DeviceRope,
        rows: usize,
        heads: usize,
        head_dim: usize,
        seq_len: usize,
        direction: f32,
        width: usize,
        offset: usize,
    ) -> Result<(), NetworkError> {
        self.rope_from(
            tensor, tables, rows, heads, head_dim, seq_len, direction, width, offset, 0,
        )
    }

    /// [`Gpu::rope`] with every sequence's first row at position `start`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rope_from(
        &self,
        tensor: &mut Act,
        tables: &DeviceRope,
        rows: usize,
        heads: usize,
        head_dim: usize,
        seq_len: usize,
        direction: f32,
        width: usize,
        offset: usize,
        start: usize,
    ) -> Result<(), NetworkError> {
        let elements = rows * heads * head_dim / 2;
        let narrow = tensor.flag();
        let (cos, sin) = (
            tables.cos.slice(start * head_dim / 2..),
            tables.sin.slice(start * head_dim / 2..),
        );
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.rope)
                .arg(tensor.destination())
                .arg(&cos)
                .arg(&sin)
                .arg(&(rows as i32))
                .arg(&(heads as i32))
                .arg(&(head_dim as i32))
                .arg(&(seq_len as i32))
                .arg(&direction)
                .arg(&(width as i32))
                .arg(&(offset as i32))
                .arg(&narrow)
                .arg(&1i32)
                .launch(cfg(elements))
                .map_err(cuda_err("RoPE kernel"))?;
        }
        Ok(())
    }

    pub(crate) fn softmax_backward(
        &self,
        grad: &mut CudaSlice<f32>,
        probabilities: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
        causal: bool,
    ) -> Result<(), NetworkError> {
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.softmax_backward)
                .arg(grad)
                .arg(probabilities)
                .arg(&(rows as i32))
                .arg(&(cols as i32))
                .arg(&i32::from(causal))
                .launch(warp_per_row_grid(rows))
                .map_err(cuda_err("attention softmax backward kernel"))?;
        }
        Ok(())
    }

    /// Causal softmax over the scores in place, writing the per-query
    /// log-sum-exp the backward pass keeps instead of the probabilities.
    pub(crate) fn softmax_lse(
        &self,
        scores: &mut CudaSlice<f32>,
        lse: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
        causal: bool,
    ) -> Result<(), NetworkError> {
        self.attention_softmax(scores, lse, rows, cols, causal, cols, 0)
    }

    /// [`Gpu::softmax_lse`] over blocks of `queries` rows that follow `offset`
    /// cached positions: under `causal`, row `q` of a block sees the first
    /// `offset + q + 1` of its `cols` scores.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_softmax(
        &self,
        scores: &mut CudaSlice<f32>,
        lse: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
        causal: bool,
        queries: usize,
        offset: usize,
    ) -> Result<(), NetworkError> {
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.softmax_lse_rows)
                .arg(scores)
                .arg(lse)
                .arg(&(rows as i32))
                .arg(&(cols as i32))
                .arg(&i32::from(causal))
                .arg(&(queries as i32))
                .arg(&(offset as i32))
                .launch(warp_per_row_grid(rows))
                .map_err(cuda_err("attention softmax kernel"))?;
        }
        Ok(())
    }

    /// Attention for one block in a single kernel: scores, causal softmax and
    /// the value matmul, with no `[seq_len, seq_len]` matrix ever written to
    /// global memory.
    ///
    /// Produces exactly the `merged` and `log_sum_exp` the three-kernel path
    /// produced, which is why the backward pass needs no change to go with it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn flash_attention(
        &self,
        flash: &crate::cuda_flash::FlashKernels,
        qkv: &Act,
        kv: &Act,
        merged: &mut Act,
        log_sum_exp: &mut CudaSlice<f32>,
        shape: FlashShape,
        scale: f32,
    ) -> Result<(), NetworkError> {
        self.flash_attention_masked(
            flash,
            qkv,
            kv,
            merged,
            log_sum_exp,
            shape,
            scale,
            FlashMask::default(),
        )
    }

    /// [`Gpu::flash_attention`] under a [`FlashMask`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn flash_attention_masked(
        &self,
        flash: &crate::cuda_flash::FlashKernels,
        qkv: &Act,
        kv: &Act,
        merged: &mut Act,
        log_sum_exp: &mut CudaSlice<f32>,
        shape: FlashShape,
        scale: f32,
        mask: FlashMask<'_>,
    ) -> Result<(), NetworkError> {
        if shape.causal
            && shape.seq_len == shape.kv_len
            && (mask.window == 0 || mask.window >= shape.seq_len)
        {
            crate::gpu_transformer::fp8_profile::tiles(
                "flash_fwd",
                shape.sequences,
                shape.seq_len,
                shape.heads,
                shape.head_dim(),
            );
        }
        debug_assert!(qkv.is_narrow() && kv.is_narrow() && merged.is_narrow());
        let config = cudarc::driver::LaunchConfig {
            grid_dim: (
                shape.seq_len.div_ceil(crate::cuda_flash::TILE) as u32,
                shape.heads as u32,
                shape.sequences as u32,
            ),
            block_dim: (crate::cuda_flash::THREADS, 1, 1),
            shared_mem_bytes: crate::cuda_flash::forward_shared_bytes(shape.head_dim()),
        };
        let flash = flash.width(shape.head_dim());
        let (queries, keys) = (qkv.all(), kv.all());
        let out = merged.destination();
        let ints = [
            shape.seq_len,
            shape.kv_len,
            shape.qkv_width,
            shape.kv_width,
            shape.query_width,
            shape.key_base,
            shape.value_base,
            shape.group,
            shape.rows,
        ]
        .map(|value| value as i32);
        let (causal, window) = (i32::from(shape.causal), mask.window as i32);
        let mut builder = self.context.stream.launch_builder(&flash.forward);
        builder.arg(&queries).arg(&keys).arg(out).arg(log_sum_exp);
        for value in &ints {
            builder.arg(value);
        }
        builder.arg(&scale).arg(&causal);
        push_mask(&mut builder, &mask, &window);
        unsafe { builder.launch(config) }.map_err(cuda_err("fused attention kernel"))?;
        Ok(())
    }

    /// The backward half of the same fusion: three kernels in place of two
    /// `[seq_len, seq_len]` buffers, six passes over them and four batched
    /// GEMMs.
    ///
    /// The query gradient is blocked over query tiles, the key and value
    /// gradients over key tiles, because each of those is the blocking under
    /// which a gradient is complete inside one block. The scores are rebuilt
    /// from the log-sum-exp in both, which costs one extra matmul and saves
    /// every byte of the round trip.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn flash_attention_backward(
        &self,
        flash: &crate::cuda_flash::FlashKernels,
        qkv: &Act,
        kv: &Act,
        merged: &Act,
        grad_merged: &Act,
        log_sum_exp: &CudaSlice<f32>,
        delta: &mut CudaSlice<f32>,
        grad_qkv: &Act,
        grad_kv: &Act,
        shape: FlashShape,
        scale: f32,
    ) -> Result<(), NetworkError> {
        self.flash_attention_backward_masked(
            flash,
            qkv,
            kv,
            merged,
            grad_merged,
            log_sum_exp,
            delta,
            grad_qkv,
            grad_kv,
            shape,
            scale,
            FlashMask::default(),
        )
    }

    /// [`Gpu::flash_attention_backward`] under the [`FlashMask`] the forward
    /// pass used.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn flash_attention_backward_masked(
        &self,
        flash: &crate::cuda_flash::FlashKernels,
        qkv: &Act,
        kv: &Act,
        merged: &Act,
        grad_merged: &Act,
        log_sum_exp: &CudaSlice<f32>,
        delta: &mut CudaSlice<f32>,
        grad_qkv: &Act,
        grad_kv: &Act,
        shape: FlashShape,
        scale: f32,
        mask: FlashMask<'_>,
    ) -> Result<(), NetworkError> {
        if shape.causal
            && shape.seq_len == shape.kv_len
            && (mask.window == 0 || mask.window >= shape.seq_len)
        {
            crate::gpu_transformer::fp8_profile::tiles(
                "flash_bwd",
                shape.sequences,
                shape.seq_len,
                shape.heads,
                shape.head_dim(),
            );
        }
        let head_dim = shape.head_dim();
        let flash = flash.width(head_dim);
        let warps = shape.heads * shape.rows;
        unsafe {
            self.context
                .stream
                .launch_builder(&flash.delta)
                .arg(&merged.all())
                .arg(&grad_merged.all())
                .arg(&mut *delta)
                .arg(&(shape.rows as i32))
                .arg(&(shape.heads as i32))
                .arg(&(shape.query_width as i32))
                .arg(&(shape.rows as i32))
                .launch(warp_per_row_grid(warps))
                .map_err(cuda_err("attention delta kernel"))?;
        }

        let delta = &*delta;
        let grad_merged_view = grad_merged.all();
        // In self-attention both kernels write disjoint columns of one
        // gradient buffer, so they take it as a shared view.
        debug_assert!(qkv.is_narrow() && kv.is_narrow() && grad_merged.is_narrow());
        debug_assert!(grad_qkv.is_narrow() && grad_kv.is_narrow());
        let qkv = qkv.all();
        let kv = kv.all();
        let window = mask.window as i32;
        let launch = |function, tiles: usize, grid_y, grad: &Act, shared_mem_bytes| {
            let config = cudarc::driver::LaunchConfig {
                grid_dim: (
                    tiles.div_ceil(crate::cuda_flash::TILE) as u32,
                    grid_y,
                    shape.sequences as u32,
                ),
                block_dim: (crate::cuda_flash::THREADS, 1, 1),
                shared_mem_bytes,
            };
            let grad = grad.all();
            let ints = [
                shape.seq_len,
                shape.kv_len,
                shape.qkv_width,
                shape.kv_width,
                shape.query_width,
                shape.key_base,
                shape.value_base,
                shape.group,
                shape.rows,
            ]
            .map(|value| value as i32);
            let causal = i32::from(shape.causal);
            let mut builder = self.context.stream.launch_builder(function);
            builder
                .arg(&qkv)
                .arg(&kv)
                .arg(&grad_merged_view)
                .arg(log_sum_exp)
                .arg(delta)
                .arg(&grad);
            for value in &ints {
                builder.arg(value);
            }
            builder.arg(&scale).arg(&causal);
            push_mask(&mut builder, &mask, &window);
            unsafe { builder.launch(config) }.map_err(cuda_err("fused attention backward kernel"))
        };
        launch(
            &flash.grad_query,
            shape.seq_len,
            shape.heads as u32,
            grad_qkv,
            crate::cuda_flash::dq_shared_bytes(head_dim),
        )?;
        launch(
            &flash.grad_key_value,
            shape.kv_len,
            (shape.heads / shape.group) as u32,
            grad_kv,
            crate::cuda_flash::dkv_shared_bytes(head_dim),
        )?;
        Ok(())
    }

    /// Rebuild the attention probabilities in place from scaled scores and the
    /// stored log-sum-exp, which is what the backward GEMMs expect to read.
    pub(crate) fn probs_from_lse(
        &self,
        scores: &mut CudaSlice<f32>,
        lse: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
        causal: bool,
    ) -> Result<(), NetworkError> {
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.probs_from_lse)
                .arg(scores)
                .arg(lse)
                .arg(&(rows as i32))
                .arg(&(cols as i32))
                .arg(&i32::from(causal))
                .launch(cfg(rows * cols))
                .map_err(cuda_err("attention probability kernel"))?;
        }
        Ok(())
    }

    /// Applies a [`FlashMask`] to scores `[heads, sequences, queries, cols]`,
    /// query `q` at position `offset + q`. Without `lse`, before the softmax:
    /// keys it may not read go to -3e38. With `lse`, after it: a padding
    /// query's probabilities are zeroed and its log-sum-exp set so that
    /// [`Gpu::probs_from_lse`] rebuilds zeros for it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_mask(
        &self,
        scores: &mut CudaSlice<f32>,
        lse: Option<&mut CudaSlice<f32>>,
        mask: FlashMask<'_>,
        rows: usize,
        cols: usize,
        queries: usize,
        sequences: usize,
        offset: usize,
    ) -> Result<(), NetworkError> {
        use cudarc::driver::PushKernelArg;
        if mask.is_empty() || (lse.is_some() && mask.valid.is_none()) {
            return Ok(());
        }
        let ints = [rows, cols, queries, sequences, offset, mask.window].map(|value| value as i32);
        let mut builder = self
            .context
            .stream
            .launch_builder(&self.context.model.attention_mask);
        builder.arg(scores);
        match lse {
            Some(lse) => builder.arg(lse),
            None => builder.arg(&NULL),
        };
        match mask.valid {
            Some(valid) => builder.arg(valid),
            None => builder.arg(&NULL),
        };
        for value in &ints {
            builder.arg(value);
        }
        unsafe { builder.launch(cfg(rows * cols)) }.map_err(cuda_err("attention mask kernel"))?;
        Ok(())
    }

    /// `target += source[offset..offset + len]`, the offset being what lets one
    /// fused weight-gradient buffer be split back into two parameters.
    /// `keep` adds into `target`; without it `target` is overwritten, which is
    /// what a gradient buffer still holding the last step's value wants.
    pub(crate) fn add(
        &self,
        target: &mut CudaSlice<f32>,
        source: &CudaSlice<f32>,
        offset: usize,
        len: usize,
        keep: bool,
    ) -> Result<(), NetworkError> {
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.add)
                .arg(target)
                .arg(source)
                .arg(&(offset as i32))
                .arg(&(len as i32))
                .arg(&i32::from(keep))
                .launch(cfg(if (len | offset).is_multiple_of(4) {
                    len / 4
                } else {
                    len
                }))
                .map_err(cuda_err("addition kernel"))?;
        }
        Ok(())
    }

    /// `dst[..n] = a * src[..n] + b * dst[..n]`, `dst` going unread at `b = 0`.
    pub(crate) fn axpby(
        &self,
        dst: &mut CudaSlice<f32>,
        src: &CudaSlice<f32>,
        n: usize,
        a: f32,
        b: f32,
    ) -> Result<(), NetworkError> {
        self.axpby_view(dst, &src.slice(..), n, a, b)
    }

    pub(crate) fn axpby_view(
        &self,
        dst: &mut CudaSlice<f32>,
        src: &CudaView<'_, f32>,
        n: usize,
        a: f32,
        b: f32,
    ) -> Result<(), NetworkError> {
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.axpby)
                .arg(dst)
                .arg(src)
                .arg(&(n as i32))
                .arg(&a)
                .arg(&b)
                .launch(cfg(n))
                .map_err(cuda_err("scaled addition kernel"))?;
        }
        Ok(())
    }

    /// Where a residual branch accumulates when its block's residual scale is
    /// not one: a zeroed buffer of its own, which [`Gpu::join`] folds into the
    /// stream scaled. At one there is none, and the branch adds straight into
    /// the stream through its last GEMM's `beta` as it always has.
    // Two extra kernels a branch while a layer warms up, none after.
    // Thread the factor into that GEMM's alpha if a profile of the warmup
    // steps ever shows these.
    pub(crate) fn branch(
        &self,
        scale: f32,
        len: usize,
    ) -> Result<Option<CudaSlice<f32>>, NetworkError> {
        if scale == 1.0 {
            Ok(None)
        } else {
            self.zeros(len).map(Some)
        }
    }

    /// `stream += scale * branch`, for a branch [`Gpu::branch`] set aside.
    pub(crate) fn join(
        &self,
        stream: &mut CudaSlice<f32>,
        branch: Option<CudaSlice<f32>>,
        scale: f32,
        len: usize,
    ) -> Result<(), NetworkError> {
        match branch {
            Some(branch) => self.axpby(stream, &branch, len, scale, 1.0),
            None => Ok(()),
        }
    }

    /// `scale * grad`, the upstream gradient a scaled residual branch reads
    /// in the backward pass; none at a scale of one, where it reads `grad`.
    pub(crate) fn scaled(
        &self,
        grad: &CudaSlice<f32>,
        len: usize,
        scale: f32,
    ) -> Result<Option<CudaSlice<f32>>, NetworkError> {
        if scale == 1.0 {
            return Ok(None);
        }
        let mut scaled = self.uninit(len)?;
        self.axpby(&mut scaled, grad, len, scale, 0.0)?;
        Ok(Some(scaled))
    }

    pub(crate) fn gather(
        &self,
        out: &mut CudaViewMut<'_, f32>,
        source: &CudaView<'_, f32>,
        rows_of: &CudaSlice<u32>,
        rows: usize,
        width: usize,
    ) -> Result<(), NetworkError> {
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.gather)
                .arg(out)
                .arg(source)
                .arg(rows_of)
                .arg(&0i32)
                .arg(&(rows as i32))
                .arg(&(width as i32))
                .launch(cfg(rows * width))
                .map_err(cuda_err("row gather kernel"))?;
        }
        Ok(())
    }

    /// `out[r] = scale[r] * source[rows_of[r]]`, or without the scale, read
    /// at `source_narrow` and written at `out`'s precision.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gather_scaled<T>(
        &self,
        out: &mut Act,
        source: &CudaView<'_, T>,
        source_narrow: bool,
        rows_of: &CudaSlice<u32>,
        scale: &CudaSlice<f32>,
        scaled: bool,
        rows: usize,
        width: usize,
    ) -> Result<(), NetworkError> {
        let narrow = out.flag();
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.gather_scaled)
                .arg(out.destination())
                .arg(source)
                .arg(rows_of)
                .arg(scale)
                .arg(&(rows as i32))
                .arg(&(width as i32))
                .arg(&i32::from(scaled))
                .arg(&i32::from(source_narrow))
                .arg(&narrow)
                .launch(cfg(rows * width))
                .map_err(cuda_err("scaled row gather kernel"))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn scatter_scaled(
        &self,
        out: &mut CudaSlice<f32>,
        source: &CudaSlice<f32>,
        rows_of: &CudaSlice<u32>,
        scale: &CudaSlice<f32>,
        rows: usize,
        width: usize,
    ) -> Result<(), NetworkError> {
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.scatter_scaled)
                .arg(out)
                .arg(source)
                .arg(rows_of)
                .arg(scale)
                .arg(&(rows as i32))
                .arg(&(width as i32))
                .launch(cfg(rows * width))
                .map_err(cuda_err("scaled row scatter kernel"))?;
        }
        Ok(())
    }

    /// Adds row `i` of `source` onto row `rows_of[i]` of `out`.
    pub(crate) fn scatter(
        &self,
        out: &mut CudaSlice<f32>,
        source: &CudaSlice<f32>,
        rows_of: &CudaSlice<u32>,
        rows: usize,
        width: usize,
    ) -> Result<(), NetworkError> {
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.scatter)
                .arg(out)
                .arg(source)
                .arg(rows_of)
                .arg(&(rows as i32))
                .arg(&(width as i32))
                .launch(cfg(rows * width))
                .map_err(cuda_err("row scatter kernel"))?;
        }
        Ok(())
    }

    /// Scatters `-upstream` into a device gradient, which is the embedding
    /// table's backward pass under the negated-gradient convention.
    pub(crate) fn scatter_negated(
        &self,
        grad: &mut CudaSlice<f32>,
        upstream: &CudaSlice<f32>,
        rows_of: &CudaSlice<u32>,
        rows: usize,
        width: usize,
    ) -> Result<(), NetworkError> {
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.scatter_negated)
                .arg(grad)
                .arg(upstream)
                .arg(rows_of)
                .arg(&(rows as i32))
                .arg(&(width as i32))
                .launch(cfg(rows * width))
                .map_err(cuda_err("embedding scatter kernel"))?;
        }
        Ok(())
    }

    /// Compute the BF16 operand and the exact peak used by FP8 packing.
    /// The forward peak belongs to the saved activation until dW consumes it.
    fn swiglu_peak<T: GateValue>(
        &self,
        gate_up: &CudaSlice<T>,
        grad_hidden: Option<&CudaSlice<T>>,
        rows: usize,
    ) -> Result<(Act, CudaSlice<u32>), NetworkError> {
        let n = gate_up.len() / 2;
        let width = n / rows;
        assert!(width.is_multiple_of(128) && width * rows == n);
        assert!(T::NARROW && gate_up.len() == 2 * n && grad_hidden.is_none_or(|g| g.len() == n));
        let mut out = self.act(if grad_hidden.is_some() { 2 * n } else { n }, true)?;
        let mut peak = self
            .context
            .stream
            .alloc_zeros(1)
            .map_err(cuda_err("SwiGLU peak"))?;
        unsafe {
            let mut launch = self
                .context
                .stream
                .launch_builder(&self.context.model.swiglu_peak);
            launch.arg(out.destination()).arg(&mut peak).arg(gate_up);
            if let Some(grad) = grad_hidden {
                launch.arg(grad);
            } else {
                launch.arg(&NULL);
            }
            launch
                .arg(&(rows as i32))
                .arg(&((width / 4) as i32))
                .launch(cfg(n / 4))
                .map_err(cuda_err("compact SwiGLU"))?;
        }
        Ok((out, peak))
    }

    pub(crate) fn swiglu<T: GateValue>(
        &self,
        gate_up: &CudaSlice<T>,
        rows: usize,
        width: usize,
        narrow: bool,
    ) -> Result<Act, NetworkError> {
        self.gated(gate_up, rows, width, narrow, false)
    }

    /// [`Gpu::swiglu`] with the tanh GELU on the first half, or SiLU.
    pub(crate) fn gated<T: GateValue>(
        &self,
        gate_up: &CudaSlice<T>,
        rows: usize,
        width: usize,
        narrow: bool,
        gelu: bool,
    ) -> Result<Act, NetworkError> {
        let mut hidden = self.act(rows * width, narrow)?;
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.swiglu_forward)
                .arg(hidden.destination())
                .arg(gate_up)
                .arg(&(rows as i32))
                .arg(&(width as i32))
                .arg(&i32::from(narrow))
                .arg(&i32::from(gelu))
                .arg(&i32::from(T::NARROW))
                .launch(cfg(if width.is_multiple_of(4) {
                    rows * width / 4
                } else {
                    rows * width
                }))
                .map_err(cuda_err("SwiGLU kernel"))?;
        }
        Ok(hidden)
    }

    /// The gate and up gradients, in the same two-halves-per-row layout the
    /// forward activations use, so the weight gradient is one wide GEMM too.
    pub(crate) fn swiglu_backward<T: GateValue>(
        &self,
        gate_up: &CudaSlice<T>,
        grad_hidden: &CudaSlice<T>,
        rows: usize,
        width: usize,
        narrow: bool,
    ) -> Result<Act, NetworkError> {
        let mut grad_gate_up = self.act(rows * 2 * width, narrow)?;
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.swiglu_backward)
                .arg(grad_gate_up.destination())
                .arg(gate_up)
                .arg(grad_hidden)
                .arg(&(rows as i32))
                .arg(&(width as i32))
                .arg(&i32::from(narrow))
                .arg(&i32::from(T::NARROW))
                .launch(cfg(if width.is_multiple_of(4) {
                    rows * width / 4
                } else {
                    rows * width
                }))
                .map_err(cuda_err("SwiGLU backward kernel"))?;
        }
        Ok(grad_gate_up)
    }

    /// AdaLN's modulation: `normalized * (1 + scale) + shift`.
    ///
    /// `triple` is `[sequences, 3 * cols]` — shift, scale and gate in that
    /// order, one row per sequence, which is where
    /// `AdaLayerNorm` puts them. `rows` is
    /// `sequences * seq_len`.
    pub(crate) fn adaln_modulate(
        &self,
        normalized: &CudaView<'_, f32>,
        triple: &CudaView<'_, f32>,
        rows: usize,
        cols: usize,
        seq_len: usize,
    ) -> Result<CudaSlice<f32>, NetworkError> {
        let mut out = self.uninit(rows * cols)?;
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.adaln_modulate)
                .arg(&mut out)
                .arg(normalized)
                .arg(triple)
                .arg(&(rows as i32))
                .arg(&(cols as i32))
                .arg(&(seq_len as i32))
                .launch(cfg(rows * cols))
                .map_err(cuda_err("AdaLN modulation kernel"))?;
        }
        Ok(out)
    }

    /// Returns `dL/dnormalized` and accumulates the shift and scale gradients
    /// into `grad_triple`, which the caller zeroed.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn adaln_modulate_backward(
        &self,
        grad_modulated: &CudaView<'_, f32>,
        normalized: &CudaView<'_, f32>,
        triple: &CudaView<'_, f32>,
        grad_triple: &mut CudaViewMut<'_, f32>,
        rows: usize,
        cols: usize,
        seq_len: usize,
    ) -> Result<CudaSlice<f32>, NetworkError> {
        let mut grad_normalized = self.uninit(rows * cols)?;
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.adaln_modulate_backward)
                .arg(&mut grad_normalized)
                .arg(grad_triple)
                .arg(grad_modulated)
                .arg(normalized)
                .arg(triple)
                .arg(&(rows as i32))
                .arg(&(cols as i32))
                .arg(&(seq_len as i32))
                .launch(cfg(rows * cols))
                .map_err(cuda_err("AdaLN modulation backward kernel"))?;
        }
        Ok(grad_normalized)
    }

    /// `residual + gate * branch`, with the gate read from `triple`'s third
    /// slot.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gate_residual(
        &self,
        residual: &CudaView<'_, f32>,
        branch: &CudaView<'_, f32>,
        triple: &CudaView<'_, f32>,
        rows: usize,
        cols: usize,
        seq_len: usize,
    ) -> Result<CudaSlice<f32>, NetworkError> {
        let mut out = self.uninit(rows * cols)?;
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.gate_residual)
                .arg(&mut out)
                .arg(residual)
                .arg(branch)
                .arg(triple)
                .arg(&(rows as i32))
                .arg(&(cols as i32))
                .arg(&(seq_len as i32))
                .launch(cfg(rows * cols))
                .map_err(cuda_err("gated residual kernel"))?;
        }
        Ok(out)
    }

    /// Returns `dL/dbranch` and accumulates the gate gradient into
    /// `grad_triple`. `dL/dresidual` is the upstream gradient unchanged.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gate_residual_backward(
        &self,
        branch: &CudaView<'_, f32>,
        triple: &CudaView<'_, f32>,
        grad_output: &CudaView<'_, f32>,
        grad_triple: &mut CudaViewMut<'_, f32>,
        rows: usize,
        cols: usize,
        seq_len: usize,
    ) -> Result<CudaSlice<f32>, NetworkError> {
        let mut grad_branch = self.uninit(rows * cols)?;
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.gate_residual_backward)
                .arg(&mut grad_branch)
                .arg(grad_triple)
                .arg(branch)
                .arg(triple)
                .arg(grad_output)
                .arg(&(rows as i32))
                .arg(&(cols as i32))
                .arg(&(seq_len as i32))
                .launch(cfg(rows * cols))
                .map_err(cuda_err("gated residual backward kernel"))?;
        }
        Ok(grad_branch)
    }

    /// Several weight matrices end to end in one buffer, which is the weight
    /// of the single wide projection that replaces them. cuBLAS is close to
    /// twice as fast on one wide shape as on two narrow ones, and the packing
    /// itself is a device-to-device copy of weight-sized buffers.
    /// `parts`' weights end to end in one buffer, narrowed if `narrow`.
    ///
    /// Packed afresh on every call, which is what a training step wants: the
    /// optimizer moves the weights between two of them. A decoder lends a
    /// [`PackMemo`] instead, because its model is borrowed and cannot change.
    pub(crate) fn pack(&self, parts: &[&Linear], narrow: bool) -> Result<Arc<Act>, NetworkError> {
        // Attention and MLA repack the same immutable projections for
        // each grouped fragment. A fragment cache uses the same identity
        // as the decoder, but lives for only one optimizer update.
        let first = parts.first().map_or(0, |p| std::ptr::from_ref(*p) as usize);
        crate::gpu_transformer::fp8_weights::pack(
            self.context,
            (first, parts.len(), narrow),
            || self.memo_pack(parts, narrow, false),
        )
    }

    fn memo_pack(
        &self,
        parts: &[&Linear],
        narrow: bool,
        int8: bool,
    ) -> Result<Arc<Act>, NetworkError> {
        // The first weight's address names the pack: no two packs a model
        // asks for start at the same weight with the same length. An int8 pack
        // takes the slot of the FP32 one: a memo belongs to one decoder, and a
        // decoder in int8 mode never asks for FP32.
        let first = parts
            .first()
            .map_or(0, |part| std::ptr::from_ref(*part) as usize);
        let key = (first, parts.len(), narrow && !int8);
        let fresh = || -> Result<Act, NetworkError> {
            if !int8 {
                return self.pack_fresh(parts, narrow);
            }
            let wide = self.pack_fresh(parts, false)?;
            let inner = parts
                .first()
                .map_or(Ok(0), |part| device_of(part).map(|d| d.cols()))?;
            self.quantized(&wide.wide(), wide.len / inner.max(1), inner)
        };
        self.memoize(key, fresh)
    }

    /// `fresh()`, kept under `key` while a decoder has lent its [`PackMemo`].
    fn memoize(
        &self,
        key: (usize, usize, bool),
        fresh: impl FnOnce() -> Result<Act, NetworkError>,
    ) -> Result<Arc<Act>, NetworkError> {
        let mut memo = self
            .context
            .packs
            .lock()
            .map_err(|_| NetworkError::Cuda("the pack memo lock was poisoned".into()))?;
        if let Some(memo) = memo.as_mut() {
            if let Some(packed) = memo.get(&key) {
                return Ok(packed.clone());
            }
            let packed = Arc::new(fresh()?);
            memo.insert(key, packed.clone());
            return Ok(packed);
        }
        drop(memo);
        Ok(Arc::new(fresh()?))
    }

    /// A norm's weight on the device, uploaded once per decoder: the memo
    /// keys it by the host buffer's address, which no weight pack shares.
    pub(crate) fn decode_norm(&self, weight: &[f32]) -> Result<Arc<Act>, NetworkError> {
        self.memoize((weight.as_ptr() as usize, weight.len(), false), || {
            let mut act = self.act(weight.len(), false)?;
            self.context
                .stream
                .memcpy_htod(weight, &mut act.wide_mut())
                .map_err(cuda_alloc_err("host to device copy", size_of_val(weight)))?;
            Ok(act)
        })
    }

    /// [`Gpu::pack`], or the same weights as int8 while a decode that asked
    /// for them runs. Every reader goes through [`Gpu::project`].
    pub(crate) fn decode_pack(
        &self,
        parts: &[&Linear],
        narrow: bool,
    ) -> Result<Arc<Act>, NetworkError> {
        let int8 = self.context.int8_decode.load(Ordering::Relaxed);
        self.memo_pack(parts, narrow, int8)
    }

    /// Host int8 rows and their scales widened to FP32 on the device, the
    /// same `q * scale` product `Quantized::dequantize` takes on the host,
    /// without widening 4x on the host and over PCIe first.
    pub(crate) fn dequantized(
        &self,
        q: &[i8],
        scales: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<CudaSlice<f32>, NetworkError> {
        let q = self
            .context
            .stream
            .clone_htod(q)
            .map_err(cuda_alloc_err("host to device copy", q.len()))?;
        let scales = self.upload(scales)?;
        let mut wide = self.uninit(rows * cols)?;
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.dequantize_q8)
                .arg(&q)
                .arg(&scales)
                .arg(&mut wide)
                .arg(&(rows as i32))
                .arg(&(cols as i32))
                .arg(&0i32)
                .launch(cfg(rows * cols))
                .map_err(cuda_err("int8 dequantize kernel"))?;
        }
        Ok(wide)
    }

    /// `rows x cols` FP32 weights on the device as int8 plus a scale per row.
    pub(crate) fn quantized(
        &self,
        weights: &CudaView<'_, f32>,
        rows: usize,
        cols: usize,
    ) -> Result<Act, NetworkError> {
        let mut act = self.act(rows * cols / 4 + 1, false)?;
        act.len = rows * cols;
        let mut scales = self.uninit(rows)?;
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.quantize_q8)
                .arg(weights)
                .arg(&mut act.bytes)
                .arg(&mut scales)
                .arg(&(rows as i32))
                .arg(&(cols as i32))
                .launch(warp_each(rows))
                .map_err(cuda_err("int8 quantize kernel"))?;
        }
        act.scales = Some(scales);
        Ok(act)
    }

    /// [`Gpu::quantized`] with a scale per `group` columns of a row.
    pub(crate) fn quantized_grouped(
        &self,
        weights: &CudaView<'_, f32>,
        rows: usize,
        cols: usize,
        group: usize,
    ) -> Result<Act, NetworkError> {
        let group = group.clamp(1, cols.max(1));
        let groups = cols.div_ceil(group);
        let mut act = self.act(rows * cols / 4 + 1, false)?;
        act.len = rows * cols;
        let mut scales = self.uninit(rows * groups)?;
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.quantize_groups_q8)
                .arg(weights)
                .arg(&mut act.bytes)
                .arg(&mut scales)
                .arg(&(rows as i32))
                .arg(&(cols as i32))
                .arg(&(group as i32))
                .launch(warp_each(rows * groups))
                .map_err(cuda_err("int8 grouped quantize kernel"))?;
        }
        act.scales = Some(scales);
        act.group = group;
        Ok(act)
    }

    /// Host int8 rows and their scales on the device as they are: the weight
    /// [`Gpu::quantized`] and [`Gpu::quantized_grouped`] make of the widened
    /// copy, without widening it. `group` is the columns one scale covers,
    /// `cols` or more for a scale per row (see `Quantized::int8`).
    pub(crate) fn int8(
        &self,
        q: &[i8],
        scales: &[f32],
        rows: usize,
        cols: usize,
        group: usize,
    ) -> Result<Act, NetworkError> {
        debug_assert_eq!(q.len(), rows * cols);
        // SAFETY: `i8` and `u8` have the same size and alignment, and every
        // bit pattern is valid for both.
        let bytes = unsafe { std::slice::from_raw_parts(q.as_ptr().cast::<u8>(), q.len()) };
        Ok(Act {
            bytes: self
                .context
                .stream
                .clone_htod(bytes)
                .map_err(cuda_alloc_err("host to device copy", bytes.len()))?,
            narrow: false,
            len: rows * cols,
            scales: Some(self.upload(scales)?),
            group: if group < cols { group } else { 0 },
            fp8: false,
        })
    }

    /// Host FP8 E4M3 rows and their row scales on the device as they are, one
    /// byte a weight (see `Quantized::from_matrix_fp8`).
    pub(crate) fn fp8(
        &self,
        bytes: &[u8],
        scales: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Act, NetworkError> {
        debug_assert_eq!(bytes.len(), rows * cols);
        debug_assert_eq!(scales.len(), rows);
        Ok(Act {
            bytes: self
                .context
                .stream
                .clone_htod(bytes)
                .map_err(cuda_alloc_err("host to device copy", bytes.len()))?,
            narrow: false,
            len: rows * cols,
            scales: Some(self.upload(scales)?),
            group: 0,
            fp8: true,
        })
    }

    /// Rows `first..first + units` of an FP8 weight widened to an operand,
    /// BF16 when `narrow`.
    pub(crate) fn widened_fp8(
        &self,
        weights: &Act,
        first: usize,
        units: usize,
        inner: usize,
        narrow: bool,
    ) -> Result<Act, NetworkError> {
        debug_assert!(weights.fp8);
        let scales = weights.scales.as_ref().expect("an FP8 weight has scales");
        let mut wide = self.act(units * inner, narrow)?;
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.dequantize_fp8)
                .arg(&weights.bytes.slice(first * inner..))
                .arg(&scales.slice(first..))
                .arg(&mut wide.bytes)
                .arg(&(units as i32))
                .arg(&(inner as i32))
                .arg(&i32::from(narrow))
                .launch(cfg(units * inner))
                .map_err(cuda_err("FP8 dequantize kernel"))?;
        }
        Ok(wide)
    }

    /// `rows` rows of `x` (BF16 when `narrow`) as E4M3 bytes and one scale a
    /// row, the way `Quantized::from_matrix_fp8` stores a weight.
    pub(crate) fn quantized_e4m3_rows(
        &self,
        x: &CudaView<'_, u8>,
        narrow: bool,
        rows: usize,
        inner: usize,
    ) -> Result<(CudaSlice<u8>, CudaSlice<f32>), NetworkError> {
        let mut q = unsafe { self.context.stream.alloc::<u8>((rows * inner).max(1)) }
            .map_err(cuda_alloc_err("device allocation", rows * inner))?;
        let mut scales = self.uninit(rows)?;
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.quantize_e4m3)
                .arg(x)
                .arg(&i32::from(narrow))
                .arg(&(inner as i32))
                .arg(&mut q)
                .arg(&mut scales)
                .launch(cudarc::driver::LaunchConfig {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(cuda_err("E4M3 row quantize kernel"))?;
        }
        Ok((q, scales))
    }

    /// [`Gpu::project_at`] for an FP8 weight on the sm_89+ FP8 GEMM `gemm`
    /// (`cuda_fp8::load`): `x` quantized to E4M3 per row, then
    /// `out = x . W^T + beta * out` in FP32. UNVERIFIED: no sm_89 or sm_120
    /// card has run it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn project_fp8_mma(
        &self,
        gemm: &CudaFunction,
        weights: &Act,
        first: usize,
        units: usize,
        inner: usize,
        x: &CudaView<'_, u8>,
        narrow: bool,
        out: &mut CudaViewMut<'_, f32>,
        rows: usize,
        beta: f32,
    ) -> Result<(), NetworkError> {
        debug_assert!(weights.fp8);
        if rows == 0 || units == 0 {
            return Ok(());
        }
        let scales = weights.scales.as_ref().expect("an FP8 weight has scales");
        let (xq, xs) = self.quantized_e4m3_rows(x, narrow, rows, inner)?;
        let tile = crate::cuda_fp8::TILE;
        unsafe {
            self.context
                .stream
                .launch_builder(gemm)
                .arg(&xq)
                .arg(&xs)
                .arg(&weights.bytes.slice(first * inner..))
                .arg(&scales.slice(first..))
                .arg(out)
                .arg(&(rows as i32))
                .arg(&(units as i32))
                .arg(&(inner as i32))
                .arg(&beta)
                .launch(cudarc::driver::LaunchConfig {
                    grid_dim: (units.div_ceil(tile) as u32, rows.div_ceil(tile) as u32, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(cuda_err("FP8 tensor-core GEMM kernel"))?;
        }
        Ok(())
    }

    /// [`Gpu::linear_packed`] for a weight that may be int8. A few rows, a
    /// decode step, read the int8 bytes directly, from [`Q8_MMA_ROWS`] on the
    /// tensor cores; more, a prompt, dequantize
    /// into a scratch copy and take cuBLAS, as does a width the GEMV's 16-byte
    /// loads do not divide.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn project(
        &self,
        weights: &Act,
        units: usize,
        inner: usize,
        x: &CudaView<'_, u8>,
        narrow: bool,
        out: &mut CudaViewMut<'_, f32>,
        rows: usize,
        beta: f32,
    ) -> Result<(), NetworkError> {
        self.project_at(weights, 0, units, inner, x, narrow, out, rows, beta)
    }

    /// [`Gpu::project`] on the `units` weight rows from `first` on, one
    /// expert of a packed set.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn project_at(
        &self,
        weights: &Act,
        first: usize,
        units: usize,
        inner: usize,
        x: &CudaView<'_, u8>,
        narrow: bool,
        out: &mut CudaViewMut<'_, f32>,
        rows: usize,
        beta: f32,
    ) -> Result<(), NetworkError> {
        let Some(scales) = &weights.scales else {
            let rows_of = weights.at(first * inner);
            return self.linear_packed(&rows_of, units, inner, x, narrow, out, rows, beta);
        };
        if weights.fp8 {
            if let Some(gemm) = &self.context.fp8_gemm {
                // Opt-in, sm_89+ only, UNVERIFIED: no such card has run it.
                return self.project_fp8_mma(
                    gemm, weights, first, units, inner, x, narrow, out, rows, beta,
                );
            }
            // Tests only: the FP8 GEMM's quality estimated on sm_86, by taking
            // `x` through E4M3 and back before the widened product.
            #[cfg(test)]
            if std::env::var_os("RB_TEST_FP8_ACTIVATIONS").is_some() {
                let (bytes, scales) = self.quantized_e4m3_rows(x, narrow, rows, inner)?;
                let codes = Act {
                    bytes,
                    narrow: false,
                    len: rows * inner,
                    scales: Some(scales),
                    group: 0,
                    fp8: true,
                };
                let x8 = self.widened_fp8(&codes, 0, rows, inner, narrow)?;
                let wide = self.widened_fp8(weights, first, units, inner, narrow)?;
                return self.linear_packed(
                    &wide.all(),
                    units,
                    inner,
                    &x8.all(),
                    narrow,
                    out,
                    rows,
                    beta,
                );
            }
            // NOTE: sm_86 has no FP8 tensor cores, so every height widens
            // into a scratch copy and takes cuBLAS, as grouped int8 does.
            let wide = self.widened_fp8(weights, first, units, inner, narrow)?;
            return self.linear_packed(&wide.all(), units, inner, x, narrow, out, rows, beta);
        }
        let bytes = weights.bytes.slice(first * inner..);
        if weights.group > 0 {
            // Grouped scales: no int8 GEMV reads them, so every height takes
            // the dequantize-then-cuBLAS path.
            let groups = inner.div_ceil(weights.group);
            let scales = scales.slice(first * groups..);
            let mut wide = self.act(units * inner, narrow)?;
            unsafe {
                self.context
                    .stream
                    .launch_builder(&self.context.model.dequantize_groups_q8)
                    .arg(&bytes)
                    .arg(&scales)
                    .arg(&mut wide.bytes)
                    .arg(&(units as i32))
                    .arg(&(inner as i32))
                    .arg(&i32::from(narrow))
                    .arg(&(weights.group as i32))
                    .launch(cfg(units * inner))
                    .map_err(cuda_err("int8 grouped dequantize kernel"))?;
            }
            return self.linear_packed(&wide.all(), units, inner, x, narrow, out, rows, beta);
        }
        let scales = scales.slice(first..);
        if rows > Q8_GEMV_ROWS || !inner.is_multiple_of(16) {
            let mut wide = self.act(units * inner, narrow)?;
            unsafe {
                self.context
                    .stream
                    .launch_builder(&self.context.model.dequantize_q8)
                    .arg(&bytes)
                    .arg(&scales)
                    .arg(&mut wide.bytes)
                    .arg(&(units as i32))
                    .arg(&(inner as i32))
                    .arg(&i32::from(narrow))
                    .launch(cfg(units * inner))
                    .map_err(cuda_err("int8 dequantize kernel"))?;
            }
            return self.linear_packed(&wide.all(), units, inner, x, narrow, out, rows, beta);
        }
        let mma = self
            .context
            .flash
            .as_ref()
            .filter(|_| narrow && inner.is_multiple_of(32) && rows >= Q8_MMA_ROWS);
        if let Some(flash) = mma {
            unsafe {
                self.context
                    .stream
                    .launch_builder(&flash.gemv_q8)
                    .arg(&bytes)
                    .arg(&scales)
                    .arg(x)
                    .arg(out)
                    .arg(&(units as i32))
                    .arg(&(inner as i32))
                    .arg(&(rows as i32))
                    .arg(&beta)
                    .launch(cudarc::driver::LaunchConfig {
                        grid_dim: (units.div_ceil(16) as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .map_err(cuda_err("int8 tensor-core GEMV kernel"))?;
            }
            return Ok(());
        }
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.gemv_q8)
                .arg(&bytes)
                .arg(&scales)
                .arg(x)
                .arg(&i32::from(narrow))
                .arg(out)
                .arg(&(units as i32))
                .arg(&(inner as i32))
                .arg(&(rows as i32))
                .arg(&beta)
                .launch(warp_each(units))
                .map_err(cuda_err("int8 GEMV kernel"))?;
        }
        Ok(())
    }

    fn pack_fresh(&self, parts: &[&Linear], narrow: bool) -> Result<Act, NetworkError> {
        let element = Act::element(narrow);
        let mut total = 0;
        for part in parts {
            let device = device_of(part)?;
            total += device.rows() * device.cols();
        }
        let mut packed = self.act(total, narrow)?;
        let mut base = 0;
        for part in parts {
            let device = device_of(part)?;
            let (units, inner) = (device.rows(), device.cols());
            let len = units * inner;
            let mut slot = packed
                .bytes
                .slice_mut(base * element..(base + len) * element);
            match device.int8() {
                Some((bytes, scales)) => unsafe {
                    self.context
                        .stream
                        .launch_builder(&self.context.model.dequantize_q8)
                        .arg(bytes)
                        .arg(scales)
                        .arg(&mut slot)
                        .arg(&(units as i32))
                        .arg(&(inner as i32))
                        .arg(&i32::from(narrow))
                        .launch(cfg(len))
                        .map_err(cuda_err("int8 dequantize kernel"))?;
                },
                None => match device.four_bit() {
                    Some((packed, scales, levels)) => unsafe {
                        self.context
                            .stream
                            .launch_builder(&self.context.model.dequantize_q4)
                            .arg(packed)
                            .arg(scales)
                            .arg(levels)
                            .arg(&mut slot)
                            .arg(&(units as i32))
                            .arg(&(inner as i32))
                            .arg(&i32::from(narrow))
                            .launch(cfg(len))
                            .map_err(cuda_err("4-bit dequantize kernel"))?;
                    },
                    None => self.cast_into(&mut slot, &device.value().slice(..), len, narrow)?,
                },
            }
            if let Some(lora) = &part.lora {
                self.fold_lora(lora, &mut slot, units, inner, narrow)?;
            }
            base += len;
        }
        Ok(packed)
    }

    /// Adds `scale * up . down` to a packed weight, which is what makes a LoRA
    /// adapter free everywhere the packed weight is read.
    ///
    /// NOTE: the adapter is materialized into the weight once per forward
    /// pass rather than carried as two extra GEMMs at every reader. That costs
    /// one `[out, in]` GEMM of inner dimension `rank` per projection per step,
    /// against two `[rows, rank]` GEMMs in the forward pass and one more in the
    /// backward pass, and it leaves the projection GEMM and the input-gradient
    /// GEMM - packed, strided, BF16, flash-attention-fed - untouched. Move the
    /// adapter to the readers if a run is ever weight-bound rather than
    /// token-bound.
    pub(crate) fn fold_lora(
        &self,
        lora: &Lora,
        slot: &mut CudaViewMut<'_, u8>,
        units: usize,
        inner: usize,
        narrow: bool,
    ) -> Result<(), NetworkError> {
        let down = device_param(&lora.down)?;
        let up = device_param(&lora.up)?;
        let rank = down.rows();
        // Both adapter matrices are FP32 on the device, and cuBLAS has no GEMM
        // from FP32 operands into a narrow output, so a narrow weight gets
        // narrowed copies of the two. They are `rank` wide, so the casts are
        // small next to the weight they fold into.
        let up = self.narrowed(&up.value().slice(..), units * rank, narrow)?;
        let down = self.narrowed(&down.value().slice(..), rank * inner, narrow)?;
        act_plain(
            self.context,
            &up.all(),
            rank,
            &down.all(),
            inner,
            narrow,
            narrow,
            slot,
            inner,
            units,
            inner,
            rank,
            lora.scale,
            1.0,
        )
    }

    /// The gate and up weights of every given feed-forward, one after another,
    /// so a routed layer pays a single allocation for all of its experts.
    pub(crate) fn pack_gate_up<'a>(
        &self,
        ffns: impl Iterator<Item = &'a SwiGlu>,
        narrow: bool,
    ) -> Result<Arc<Act>, NetworkError> {
        let mut parts = Vec::new();
        for ffn in ffns {
            parts.push(&ffn.gate);
            parts.push(&ffn.up);
        }
        self.decode_pack(&parts, narrow)
    }

    /// The down projections of the given feed-forwards, one after another.
    ///
    /// The routed path packs them for the same reason the dense path does:
    /// a packed weight is where a LoRA adapter is folded in, so the readers
    /// of the routed expert's output projection need no adapter of their own.
    pub(crate) fn pack_down<'a>(
        &self,
        ffns: impl Iterator<Item = &'a SwiGlu>,
        narrow: bool,
    ) -> Result<Arc<Act>, NetworkError> {
        let parts: Vec<&Linear> = ffns.map(|ffn| &ffn.down).collect();
        self.decode_pack(&parts, narrow)
    }

    /// `out = x . weight^T + beta * out` for a weight that is a plain buffer
    /// rather than a parameter, which is what the packed gate-and-up is.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_packed<O: DevicePtrMut<f32>>(
        &self,
        weights: &CudaView<'_, u8>,
        units: usize,
        inner: usize,
        x: &CudaView<'_, u8>,
        narrow: bool,
        out: &mut O,
        rows: usize,
        beta: f32,
    ) -> Result<(), NetworkError> {
        act_rhs_transposed(
            self.context,
            x,
            inner,
            weights,
            inner,
            narrow,
            false,
            out,
            units,
            rows,
            units,
            inner,
            1.0,
            beta,
        )
    }

    /// [`Gpu::linear_packed`] straight into a narrow result.
    ///
    /// Only for a result whose readers all take narrow input: cuBLAS writes
    /// BF16 itself, so there is no cast kernel and no FP32 round trip.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_packed_act(
        &self,
        weights: &CudaView<'_, u8>,
        units: usize,
        inner: usize,
        x: &CudaView<'_, u8>,
        narrow: bool,
        out: &mut Act,
        rows: usize,
    ) -> Result<(), NetworkError> {
        let out_narrow = out.is_narrow();
        act_rhs_transposed(
            self.context,
            x,
            inner,
            weights,
            inner,
            narrow,
            out_narrow,
            out.destination(),
            units,
            rows,
            units,
            inner,
            1.0,
            0.0,
        )
    }

    /// The input-gradient half of [`Gpu::linear_packed`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_packed_backward_input<T, O: DevicePtrMut<T>>(
        &self,
        weights: &CudaView<'_, u8>,
        units: usize,
        inner: usize,
        grad_output: &CudaView<'_, u8>,
        narrow: bool,
        out_narrow: bool,
        out: &mut O,
        rows: usize,
        beta: f32,
    ) -> Result<(), NetworkError> {
        act_plain(
            self.context,
            grad_output,
            units,
            weights,
            inner,
            narrow,
            out_narrow,
            out,
            inner,
            rows,
            inner,
            units,
            1.0,
            beta,
        )
    }

    /// [`Gpu::accumulate_weight_grad`] over [`Act`] operands, for the dense
    /// projections whose weights are packed narrow.
    pub(crate) fn accumulate_weight_grad_act(
        &self,
        weight: &mut DeviceParam,
        grad_output: &CudaView<'_, u8>,
        input: &CudaView<'_, u8>,
        narrow: bool,
        rows: usize,
    ) -> Result<(), NetworkError> {
        if weight.is_frozen() {
            return Ok(());
        }
        let (units, cols) = (weight.rows(), weight.cols());
        if narrow && weight.stage_sgd(grad_output, units, input, rows)? {
            return Ok(());
        }
        let beta = weight.grad_beta();
        act_lhs_transposed(
            self.context,
            grad_output,
            units,
            input,
            cols,
            narrow,
            false,
            weight.negated_grad_mut(),
            cols,
            rows,
            units,
            cols,
            -1.0,
            beta,
        )
    }

    /// For large narrow projections, read each column band with the packed
    /// row stride and write directly into its parameter. Small products
    /// share a single GEMM to amortize launch costs.
    pub(crate) fn accumulate_packed_grad(
        &self,
        parts: &mut [&mut DeviceParam],
        grad: &CudaView<'_, u8>,
        input: &CudaView<'_, u8>,
        narrow: bool,
        rows: usize,
    ) -> Result<(), NetworkError> {
        if parts.iter().all(|part| part.is_frozen()) {
            return Ok(());
        }
        debug_assert!(
            parts.iter().all(|part| !part.is_frozen()),
            "a packed projection freezes as a unit"
        );
        let inner = parts[0].cols();
        let units: usize = parts.iter().map(|part| part.rows()).sum();
        if narrow
            && inner >= 512
            && parts.iter().all(|p| p.rows() >= 256)
            && crate::gpu_transformer::spark_fp8::mode().is_none()
        {
            let mut first = 0;
            for part in parts {
                let count = part.rows();
                if part.stage_sgd(
                    &grad.slice(first * Act::element(narrow)..),
                    units,
                    input,
                    rows,
                )? {
                    first += count;
                    continue;
                }
                let beta = part.grad_beta();
                act_lhs_transposed(
                    self.context,
                    &grad.slice(first * Act::element(narrow)..),
                    units,
                    input,
                    inner,
                    narrow,
                    false,
                    part.negated_grad_mut(),
                    inner,
                    rows,
                    count,
                    inner,
                    -1.0,
                    beta,
                )?;
                first += count;
            }
            return Ok(());
        }
        let mut scratch = self.uninit(units * inner)?;
        act_lhs_transposed(
            self.context,
            grad,
            units,
            input,
            inner,
            narrow,
            false,
            &mut scratch,
            inner,
            rows,
            units,
            inner,
            -1.0,
            0.0,
        )?;
        let mut base = 0;
        for part in parts {
            let len = part.rows() * inner;
            let keep = part.grad_beta() != 0.0;
            self.add(part.negated_grad_mut(), &scratch, base, len, keep)?;
            base += len;
        }
        Ok(())
    }

    /// One projection's weight gradients: the base weight's unless it is
    /// frozen, and its adapter's if it has one.
    ///
    /// `dL/dinput` is not this function's business either way. The packed
    /// weight the input-gradient GEMM reads already carries
    /// `scale * up . down`, folded in by [`Gpu::fold_lora`].
    pub(crate) fn accumulate_projection_grad(
        &self,
        linear: &mut Linear,
        grad_output: &CudaView<'_, u8>,
        input: &CudaView<'_, u8>,
        narrow: bool,
        rows: usize,
    ) -> Result<(), NetworkError> {
        let units = linear.out_features();
        self.accumulate_weight_grad_act(device_of_mut(linear)?, grad_output, input, narrow, rows)?;
        match &mut linear.lora {
            Some(lora) => self.accumulate_lora_grad(lora, grad_output, units, input, narrow, rows),
            None => Ok(()),
        }
    }

    /// [`Gpu::accumulate_projection_grad`] for projections that share one wide
    /// GEMM, each adapter reading its own column band of the fused gradient.
    pub(crate) fn accumulate_packed_projection_grad(
        &self,
        parts: &mut [&mut Linear],
        grad_output: &CudaView<'_, u8>,
        input: &CudaView<'_, u8>,
        narrow: bool,
        rows: usize,
    ) -> Result<(), NetworkError> {
        let stride: usize = parts.iter().map(|part| part.out_features()).sum();
        {
            let mut devices = Vec::with_capacity(parts.len());
            for part in parts.iter_mut() {
                devices.push(device_of_mut(part)?);
            }
            self.accumulate_packed_grad(&mut devices, grad_output, input, narrow, rows)?;
        }
        let element = Act::element(narrow);
        let mut base = 0;
        for part in parts.iter_mut() {
            let units = part.out_features();
            if let Some(lora) = &mut part.lora {
                self.accumulate_lora_grad(
                    lora,
                    &grad_output.slice(base * element..),
                    stride,
                    input,
                    narrow,
                    rows,
                )?;
            }
            base += units;
        }
        Ok(())
    }

    /// `-dL/dup` and `-dL/ddown` for one adapter.
    ///
    /// `grad_stride` is the row stride of the buffer `grad_output` points
    /// into, which is wider than the projection whenever several projections
    /// share one fused gradient. The adapter's own width comes from `up`.
    pub(crate) fn accumulate_lora_grad(
        &self,
        lora: &mut Lora,
        grad_output: &CudaView<'_, u8>,
        grad_stride: usize,
        input: &CudaView<'_, u8>,
        narrow: bool,
        rows: usize,
    ) -> Result<(), NetworkError> {
        let (rank, inner) = {
            let down = device_param(&lora.down)?;
            (down.rows(), down.cols())
        };
        let units = device_param(&lora.up)?.rows();
        // One cuBLAS call reads one operand type, and the activations here may
        // be BF16 while the adapter is always FP32, so the adapter matrices
        // are cast to match. They are rank-sized: the cast is noise next to
        // the GEMM that reads them.
        let down_act = self.narrowed(
            &device_param(&lora.down)?.value().slice(..),
            rank * inner,
            narrow,
        )?;
        let up_act = self.narrowed(
            &device_param(&lora.up)?.value().slice(..),
            units * rank,
            narrow,
        )?;

        // The same `[rows, rank]` intermediate the forward pass would have
        // produced, had the adapter not been folded into the weight. Recomputing
        // it costs one thin GEMM; caching it would cost a buffer per projection
        // per layer for the whole depth of the backward pass.
        let mut hidden = self.act(rows * rank, narrow)?;
        act_rhs_transposed(
            self.context,
            input,
            inner,
            &down_act.all(),
            inner,
            narrow,
            narrow,
            hidden.destination(),
            rank,
            rows,
            rank,
            inner,
            lora.scale,
            0.0,
        )?;
        {
            let up = device_param_mut(&mut lora.up)?;
            let beta = up.grad_beta();
            act_lhs_transposed(
                self.context,
                grad_output,
                grad_stride,
                &hidden.all(),
                rank,
                narrow,
                false,
                up.negated_grad_mut(),
                rank,
                rows,
                units,
                rank,
                -1.0,
                beta,
            )?;
        }

        let mut grad_hidden = self.act(rows * rank, narrow)?;
        act_plain(
            self.context,
            grad_output,
            grad_stride,
            &up_act.all(),
            rank,
            narrow,
            narrow,
            grad_hidden.destination(),
            rank,
            rows,
            rank,
            units,
            lora.scale,
            0.0,
        )?;
        let down = device_param_mut(&mut lora.down)?;
        let beta = down.grad_beta();
        act_lhs_transposed(
            self.context,
            &grad_hidden.all(),
            rank,
            input,
            inner,
            narrow,
            false,
            down.negated_grad_mut(),
            inner,
            rows,
            rank,
            inner,
            -1.0,
            beta,
        )
    }
}

/// The device mirror of a LoRA matrix, or an error naming what is missing.
fn unsupported_mixer(mixer: &Mixer) -> NetworkError {
    NetworkError::InvalidConfig(format!(
        "the device path does not support {:?} mixers yet",
        mixer.kind()
    ))
}

fn device_param(param: &Param) -> Result<&DeviceParam, NetworkError> {
    param
        .device
        .as_deref()
        .ok_or_else(|| NetworkError::Cuda("a LoRA adapter is not resident on the device".into()))
}

fn device_param_mut(param: &mut Param) -> Result<&mut DeviceParam, NetworkError> {
    param
        .device
        .as_deref_mut()
        .ok_or_else(|| NetworkError::Cuda("a LoRA adapter is not resident on the device".into()))
}

/// The device mirror of a projection, or an error naming the layer that is
/// still host-resident.
/// The output projection: an untied `lm_head`, or the embedding table when the
/// weights are tied.
fn head_of(model: &TransformerLm) -> Result<&DeviceParam, NetworkError> {
    match &model.lm_head {
        Some(head) => device_of(head),
        None => model.embedding.weight.device.as_deref().ok_or_else(|| {
            NetworkError::Cuda("the embedding table is not resident on the device".into())
        }),
    }
}

fn head_of_mut(model: &mut TransformerLm) -> Result<&mut DeviceParam, NetworkError> {
    match &mut model.lm_head {
        Some(head) => device_of_mut(head),
        None => model.embedding.weight.device.as_deref_mut().ok_or_else(|| {
            NetworkError::Cuda("the embedding table is not resident on the device".into())
        }),
    }
}

pub(crate) fn device_of(linear: &Linear) -> Result<&DeviceParam, NetworkError> {
    linear
        .weight
        .device
        .as_deref()
        .ok_or_else(|| NetworkError::Cuda("a projection is not resident on the device".into()))
}

pub(crate) fn device_of_mut(linear: &mut Linear) -> Result<&mut DeviceParam, NetworkError> {
    linear
        .weight
        .device
        .as_deref_mut()
        .ok_or_else(|| NetworkError::Cuda("a projection is not resident on the device".into()))
}

/// The device path implements the SwiGLU shape only, which is what
/// [`TransformerBuilder`](crate::transformer::TransformerBuilder) builds.
pub(crate) fn unsupported(kind: &str) -> NetworkError {
    NetworkError::UnsupportedCuda(format!(
        "the device training path implements SwiGLU feed-forwards and MoE layers, not {kind}"
    ))
}

/// Device-resident forward pass over a packed batch.
///
/// Returns the logits on the host, because the caller's loss is a host
/// computation, and a cache of device buffers for [`backward`]. The logits are
/// `[rows, vocab_size]`, which for a real vocabulary is the largest tensor in
/// the step by a wide margin; [`train_step`] exists so that the training path
/// never has to materialize it.
pub(crate) fn forward(
    model: &TransformerLm,
    context: &Arc<GpuContext>,
    batch: &TokenBatch,
    memory: Option<&Matrix>,
    training: bool,
    carry: Option<&mut [Vec<MixerState>]>,
) -> Result<(Matrix, GpuCache), NetworkError> {
    let cache = forward_hidden(model, context, batch, memory, training, carry)?;
    let gpu = Gpu { context };
    let rows = cache.stack.rows;
    let logits = gpu.linear(head_of(model)?, &cache.final_output.wide(), rows)?;
    let logits = gpu.matrix(&logits, rows, model.embedding.vocab_size())?;
    Ok((logits, cache))
}

/// Everything [`forward`] does except the language-model head, which the two
/// callers want in different shapes.
fn forward_hidden(
    model: &TransformerLm,
    context: &Arc<GpuContext>,
    batch: &TokenBatch,
    memory: Option<&Matrix>,
    training: bool,
    mut carry: Option<&mut [Vec<MixerState>]>,
) -> Result<GpuCache, NetworkError> {
    let gpu = Gpu { context };
    let rows = batch.rows();
    let seq_len = batch.seq_len();
    let sequences = batch.batch();
    let d_model = model.config.d_model;
    let vocab = model.embedding.vocab_size();

    for &id in batch.ids() {
        if id as usize >= vocab {
            return Err(NetworkError::TokenOutOfRange {
                id,
                vocab_size: vocab,
            });
        }
    }

    let layout = batch.layout();
    let flags: Vec<i32> = (0..rows)
        .map(|row| i32::from(layout.is_valid(row)))
        .collect();
    let valid_tokens = flags.iter().filter(|&&flag| flag != 0).count();
    let valid = gpu.upload_flags(&flags)?;
    let ids = gpu.upload_indices(batch.ids())?;

    let embedding = model.embedding.weight.device.as_ref().ok_or_else(|| {
        NetworkError::Cuda("the embedding table is not resident on the device".into())
    })?;
    let mut hidden = gpu.uninit(rows * d_model)?;
    gpu.gather(
        &mut hidden.slice_mut(..),
        &embedding.value().slice(..),
        &ids,
        rows,
        d_model,
    )?;

    let fusing = match (&model.config.ngram_memory, memory) {
        (Some(config), Some(memory)) => Some(DeviceMemory::new(
            &gpu,
            &model.memory_fusions,
            &config.fuse_before,
            memory,
            d_model,
        )?),
        _ => None,
    };
    let shape = Shape {
        rows,
        seq_len,
        sequences,
    };
    let (hidden, stack, routed) = match (&model.config.mor, model.config.looping) {
        (Some(_), Some(_)) => {
            // Repeated passes share the same BF16 weights. Checkpointing
            // deliberately releases packs so it can bound device memory.
            let reuse = training && context.mixed_precision && !model.checkpoint.iter().any(|&v| v);
            let (hidden, stack, routed) =
                crate::gpu_transformer::fp8_weights::with_forward_packs(reuse, || {
                    forward_routed(
                        model,
                        &gpu,
                        hidden,
                        &flags,
                        shape,
                        fusing.as_ref(),
                        training,
                        carry.as_deref_mut(),
                    )
                })?;
            (hidden, stack, Some(routed))
        }
        _ => {
            let (hidden, mut stack, mass) = run_stack(
                &gpu,
                &model.blocks,
                model.config.schedule(),
                model.config.schedule_passes(),
                &model.checkpoint,
                hidden,
                valid,
                valid_tokens,
                None,
                shape,
                carry,
                0,
                fusing.as_ref(),
            )?;
            pool_balance(&model.blocks, &mut [&mut stack], &[mass], 0.0);
            (hidden, stack, None)
        }
    };

    let final_weight = gpu.upload(&model.final_norm.weight.value.data)?;
    // The head narrows its own operands, so the last norm stays FP32.
    let (final_output, final_inverse_rms, _) = gpu.rmsnorm(
        &hidden,
        &final_weight.as_view(),
        rows,
        d_model,
        model.final_norm.eps,
        false,
        false,
    )?;

    Ok(GpuCache {
        depth_training: training && routed.is_some(),
        stack,
        ids,
        final_input: hidden,
        final_inverse_rms,
        final_weight,
        final_output,
        routed,
        memory: fusing,
    })
}

/// A batch's rows, rows per sequence and sequences.
#[derive(Clone, Copy)]
struct Shape {
    rows: usize,
    seq_len: usize,
    sequences: usize,
}

/// The depth-routed forward, as the host's `forward_batch_core`: the
/// prelude, each loop pass over the tokens its router keeps, gated into the
/// residual, then the coda. Returns the coda's stack, which carries the
/// whole forward's auxiliary loss and expert loads.
#[allow(clippy::too_many_arguments)]
fn forward_routed(
    model: &TransformerLm,
    gpu: &Gpu<'_>,
    hidden: CudaSlice<f32>,
    flags: &[i32],
    shape: Shape,
    fusing: Option<&DeviceMemory>,
    training: bool,
    mut carry: Option<&mut [Vec<MixerState>]>,
) -> Result<(CudaSlice<f32>, GpuStack, Routed), NetworkError> {
    let mor = model.config.mor.as_ref().expect("depth routing");
    let looping = model.config.looping.expect("depth routing needs a loop");
    let Shape { rows, seq_len, .. } = shape;
    let d_model = model.config.d_model;
    let loop_end = looping.start + looping.len;
    let checkpoint = &model.checkpoint;
    let valid_tokens = flags.iter().filter(|&&flag| flag != 0).count();
    // Each sequence's absolute first position, which depth routing reads.
    let offsets: Vec<usize> = match carry.as_deref() {
        Some(carry) => carry
            .iter()
            .map(|states| states.first().map_or(0, MixerState::len))
            .collect(),
        None => vec![0; shape.sequences],
    };
    let positions: Vec<usize> = (0..rows)
        .map(|row| offsets[row / seq_len] + row % seq_len)
        .collect();
    let mut masses = Vec::with_capacity(looping.count + 2);
    let (mut hidden, mut prelude, mass) = run_stack(
        gpu,
        &model.blocks,
        (0..looping.start).collect(),
        vec![0; looping.start],
        checkpoint,
        hidden,
        gpu.upload_flags(flags)?,
        valid_tokens,
        None,
        shape,
        carry.as_deref_mut(),
        0,
        fusing,
    )?;
    masses.push(mass);

    let rows_of = gpu.upload_indices(&(0..rows as u32).collect::<Vec<_>>())?;
    let mut candidates: Vec<bool> = flags.iter().map(|&flag| flag != 0).collect();
    let mut passes = Vec::with_capacity(looping.count);
    let mut depth_loss = 0.0;
    for pass in 0..looping.count {
        // The router's GEMV on the device, its sigmoid and the selection on
        // the host: one read-back of `rows` logits a pass.
        let router = gpu.upload(&model.depth_routers[pass].weight.value.data)?;
        let mut logits = gpu.zeros(rows)?;
        gemm_rhs_transposed(
            gpu.context,
            &hidden,
            d_model,
            &router,
            d_model,
            &mut logits,
            1,
            rows,
            1,
            d_model,
            1.0f32,
            0.0f32,
        )?;
        let logits = gpu.download(&logits)?;
        let gates: Vec<f32> = logits
            .iter()
            .zip(&candidates)
            .map(|(&logit, &candidate)| {
                if candidate {
                    mor.alpha * crate::gated_delta::sigmoid(logit)
                } else {
                    0.0
                }
            })
            .collect();
        let selection = model.select_depth(
            pass,
            &candidates,
            &gates,
            &logits,
            &positions,
            seq_len,
            training,
        )?;
        depth_loss += selection.aux_loss;
        let first_state = looping.start + pass * looping.len;
        let scale: Vec<f32> = selection
            .active
            .iter()
            .zip(&gates)
            .map(|(&active, &gate)| if active { gate - selection.shift } else { 0.0 })
            .collect();
        let read_only = crate::transformer::read_only_rows(
            mor.exited,
            flags.iter().map(|&flag| flag != 0),
            &selection.active,
        );
        let scale = gpu.upload(&scale)?;
        let input = gpu
            .context
            .stream
            .clone_dtod(&hidden)
            .map_err(cuda_err("device copy"))?;
        let (stack, output) = if selection.active.contains(&true) {
            let active: Vec<i32> = selection.active.iter().map(|&a| i32::from(a)).collect();
            let count = active.iter().filter(|&&a| a != 0).count();
            // The mixers see the active rows and the read-only ones.
            let seen: Vec<i32> = if read_only.is_empty() {
                active.clone()
            } else {
                flags.to_vec()
            };
            let seen_count = seen.iter().filter(|&&a| a != 0).count();
            // The feed forwards run on the active rows gathered.
            // The mixers mask the inactive rows instead of compacting
            // them; compact GDN and window rows too if probe 1 shows the masked
            // rows cost more than 5% of the step.
            let compact = if active != flags {
                let rows_of: Vec<u32> = (0..rows as u32)
                    .filter(|&row| selection.active[row as usize])
                    .collect();
                let frozen = Frozen::new(gpu, &hidden, &read_only, d_model)?;
                Some(Compact {
                    rows_of: gpu.upload_indices(&rows_of)?,
                    valid: gpu.upload_flags(&vec![1; count])?,
                    count,
                    holes: seen != flags,
                    frozen,
                })
            } else {
                None
            };
            let (output, stack, mass) = run_stack(
                gpu,
                &model.blocks,
                (looping.start..loop_end).collect(),
                vec![pass; looping.len],
                checkpoint,
                gpu.context
                    .stream
                    .clone_dtod(&hidden)
                    .map_err(cuda_err("device copy"))?,
                gpu.upload_flags(&seen)?,
                seen_count,
                compact,
                shape,
                carry.as_deref_mut(),
                first_state,
                fusing,
            )?;
            masses.push(mass);
            // `hidden += g * output` on the active rows; `g` is zero elsewhere.
            if pass == 0 && model.config.direct_first() {
                hidden = gpu
                    .context
                    .stream
                    .clone_dtod(&output)
                    .map_err(cuda_err("first pass"))?;
            } else {
                gpu.scatter_scaled(&mut hidden, &output, &rows_of, &scale, rows, d_model)?;
            }
            (Some(stack), Some(output))
        } else if read_only.is_empty() {
            // No token takes the pass: its states skip the chunk.
            for states in carry.iter_mut().flat_map(|carry| carry.iter_mut()) {
                for state in &mut states[first_state..first_state + looping.len] {
                    state.skip(seq_len);
                }
            }
            (None, None)
        } else {
            // Read-only rows still write into a carried state, each block
            // from their frozen stream; the outputs are dropped.
            // Runs each whole block for its mixer's writes; a
            // mixer-only write if a pass without active rows shows in a profile.
            if let Some(carry) = carry.as_deref_mut() {
                for (offset, index) in (looping.start..loop_end).enumerate() {
                    run_stack(
                        gpu,
                        &model.blocks,
                        vec![index],
                        vec![pass],
                        &[],
                        gpu.context
                            .stream
                            .clone_dtod(&hidden)
                            .map_err(cuda_err("device copy"))?,
                        gpu.upload_flags(flags)?,
                        valid_tokens,
                        None,
                        shape,
                        Some(&mut *carry),
                        first_state + offset,
                        None,
                    )?;
                }
            }
            (None, None)
        };
        candidates = selection.active.clone();
        passes.push(DevicePass {
            stack,
            input,
            output,
            router,
            scale,
            active: selection.active,
            gates,
            aux_grad: selection.aux_grad,
            quantile: selection.quantile,
        });
    }

    let coda = model.config.n_layers - loop_end;
    let (hidden, mut stack, mass) = run_stack(
        gpu,
        &model.blocks,
        (loop_end..model.config.n_layers).collect(),
        vec![0; coda],
        checkpoint,
        hidden,
        gpu.upload_flags(flags)?,
        valid_tokens,
        None,
        shape,
        carry,
        loop_end + (looping.count - 1) * looping.len,
        fusing,
    )?;
    masses.push(mass);
    {
        let mut stacks: Vec<&mut GpuStack> = std::iter::once(&mut prelude)
            .chain(passes.iter_mut().filter_map(|pass| pass.stack.as_mut()))
            .chain(std::iter::once(&mut stack))
            .collect();
        pool_balance(&model.blocks, &mut stacks, &masses, depth_loss);
    }
    stack.loads = std::iter::once(&prelude)
        .chain(passes.iter().filter_map(|pass| pass.stack.as_ref()))
        .chain(std::iter::once(&stack))
        .flat_map(|stack| stack.loads.clone())
        .collect();
    Ok((
        hidden,
        stack,
        Routed {
            prelude,
            passes,
            rows_of,
        },
    ))
}

/// The blocks `schedule` names, in its order, over `hidden`, returning the
/// last one's output.
#[allow(clippy::too_many_arguments)]
fn forward_stack(
    gpu: &Gpu<'_>,
    blocks: &[TransformerBlock],
    schedule: Vec<usize>,
    passes: Vec<usize>,
    checkpoint: &[bool],
    hidden: CudaSlice<f32>,
    valid: CudaSlice<i32>,
    valid_tokens: usize,
    rows: usize,
    seq_len: usize,
    sequences: usize,
    carry: Option<&mut [Vec<MixerState>]>,
) -> Result<(CudaSlice<f32>, GpuStack), NetworkError> {
    let shape = Shape {
        rows,
        seq_len,
        sequences,
    };
    let (hidden, mut stack, mass) = run_stack(
        gpu,
        blocks,
        schedule,
        passes,
        checkpoint,
        hidden,
        valid,
        valid_tokens,
        None,
        shape,
        carry,
        0,
        None,
    )?;
    pool_balance(blocks, &mut [&mut stack], &[mass], 0.0);
    Ok((hidden, stack))
}

/// The balance loss of each routed block over its load in every stack, the
/// host's MoeLayer::pool_passes, added with `extra` to the last stack's
/// auxiliary loss, which then holds them all; every stack's `pooled` becomes
/// the totals its balance gradient reads.
fn pool_balance(
    blocks: &[TransformerBlock],
    stacks: &mut [&mut GpuStack],
    masses: &[Vec<Vec<f32>>],
    extra: f32,
) {
    let mut auxiliary_loss = stacks.iter().map(|stack| stack.auxiliary_loss).sum::<f32>() + extra;
    let mut pooled = vec![(Vec::new(), 0, Vec::new()); blocks.len()];
    for (stack, mass) in stacks.iter().zip(masses) {
        for (index, ((counts, tokens), mass)) in stack.pooled.iter().zip(mass).enumerate() {
            let (sum_counts, sum_tokens, sum_mass): &mut (Vec<usize>, usize, Vec<f32>) =
                &mut pooled[index];
            // A stack without this block reports empty sums; never shrink.
            sum_counts.resize(sum_counts.len().max(counts.len()), 0);
            sum_mass.resize(sum_mass.len().max(mass.len()), 0.0);
            sum_counts
                .iter_mut()
                .zip(counts)
                .for_each(|(sum, n)| *sum += n);
            sum_mass.iter_mut().zip(mass).for_each(|(sum, m)| *sum += m);
            *sum_tokens += tokens;
        }
    }
    for (block, (counts, tokens, mass)) in blocks.iter().zip(&pooled) {
        if let FeedForward::Moe(moe) = &block.feed_forward
            && *tokens > 0
        {
            let slots = (tokens * moe.config.experts_per_token) as f32;
            let balance: f32 = counts
                .iter()
                .zip(mass)
                .map(|(&count, &mass)| (count as f32 / slots) * (mass / *tokens as f32))
                .sum();
            auxiliary_loss += moe.config.num_experts as f32 * moe.config.aux_loss_weight * balance;
        }
    }
    let totals: Vec<(Vec<usize>, usize)> = pooled
        .into_iter()
        .map(|(counts, tokens, _)| (counts, tokens))
        .collect();
    let last = stacks.len() - 1;
    for (at, stack) in stacks.iter_mut().enumerate() {
        stack.pooled = totals.clone();
        stack.auxiliary_loss = if at == last { auxiliary_loss } else { 0.0 };
    }
}

/// [`forward_stack`] before the balance loss ([`pool_balance`]): returns
/// each block's pooled probability mass beside the stack. A pass reads and
/// advances carried state `first_state` plus its position, and a block an
/// n-gram fusion sits before takes it first.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn run_stack(
    gpu: &Gpu<'_>,
    blocks: &[TransformerBlock],
    schedule: Vec<usize>,
    passes: Vec<usize>,
    checkpoint: &[bool],
    mut hidden: CudaSlice<f32>,
    valid: CudaSlice<i32>,
    valid_tokens: usize,
    compact: Option<Compact>,
    shape: Shape,
    mut carry: Option<&mut [Vec<MixerState>]>,
    first_state: usize,
    fusing: Option<&DeviceMemory>,
) -> Result<(CudaSlice<f32>, GpuStack, Vec<Vec<f32>>), NetworkError> {
    let Shape {
        rows,
        seq_len,
        sequences,
    } = shape;
    let mut caches = Vec::with_capacity(schedule.len());
    let mut carried = Vec::with_capacity(schedule.len());
    let mut fused = Vec::with_capacity(schedule.len());
    let mut loads = Vec::new();
    let mut auxiliary_loss = 0.0;
    // Per block: pooled expert counts, valid tokens and probability mass.
    let mut pooled = vec![(Vec::new(), 0, Vec::new()); blocks.len()];
    for (position, (&index, &pass)) in schedule.iter().zip(&passes).enumerate() {
        let state = first_state + position;
        let mut states: Option<Vec<MixerState>> = carry
            .as_deref()
            .map(|carry| carry.iter().map(|stream| stream[state].clone()).collect());
        let checkpointed = checkpoint.get(index) == Some(&true);
        carried.push(states.clone().filter(|_| checkpointed));
        let point = fusing.and_then(|memory| {
            let point = memory.before.iter().position(|&before| before == index)?;
            Some((point, memory))
        });
        fused.push(match point {
            Some((point, memory)) => {
                let (output, saved) = fuse_forward(gpu, memory, point, hidden)?;
                hidden = output;
                Some(saved)
            }
            None => None,
        });
        if let Some(frozen) = compact.as_ref().and_then(|compact| compact.frozen.as_ref()) {
            frozen.overwrite(gpu, &mut hidden, blocks[index].d_model())?;
        }
        let (output, cache) = forward_block(
            gpu,
            &blocks[index],
            hidden,
            &valid,
            valid_tokens,
            rows,
            seq_len,
            sequences,
            pass,
            &mut auxiliary_loss,
            states.as_deref_mut(),
            compact.as_ref(),
        )?;
        if let (Some(carry), Some(states)) = (carry.as_deref_mut(), states) {
            for (stream, value) in carry.iter_mut().zip(states) {
                stream[state] = value;
            }
        }
        if let FfnCache::Moe(moe) = &cache.feed_forward {
            let slots = moe.routed.max(1) as f32;
            loads.push(moe.counts.iter().map(|&n| n as f32 / slots).collect());
            let (counts, tokens, mass) = &mut pooled[index];
            counts.resize(moe.counts.len(), 0);
            mass.resize(moe.mass.len(), 0.0);
            counts
                .iter_mut()
                .zip(&moe.counts)
                .for_each(|(sum, n)| *sum += n);
            mass.iter_mut()
                .zip(&moe.mass)
                .for_each(|(sum, m)| *sum += m);
            *tokens += compact
                .as_ref()
                .map_or(valid_tokens, |compact| compact.count);
        }
        caches.push(if checkpointed {
            Saved::Input(cache.input)
        } else {
            Saved::Cache(cache)
        });
        hidden = output;
    }
    let (pooled, mass): (Vec<_>, Vec<_>) = pooled
        .into_iter()
        .map(|(counts, tokens, mass)| ((counts, tokens), mass))
        .unzip();
    Ok((
        hidden,
        GpuStack {
            rows,
            seq_len,
            sequences,
            valid_tokens,
            valid,
            blocks: caches,
            carried,
            schedule,
            passes,
            pooled,
            loads,
            auxiliary_loss,
            compact,
            fused,
        },
        mass,
    ))
}

/// A stack of blocks whose input and output are hidden states on the host
/// rather than token ids and logits: a vision transformer's, whose patch
/// projection, norm, pooling and head are small enough to stay there.
///
/// Every row is a real position, so nothing is masked out.
pub(crate) fn stack_forward(
    blocks: &[TransformerBlock],
    context: &Arc<GpuContext>,
    input: &Matrix,
    seq_len: usize,
) -> Result<(Matrix, GpuStack), NetworkError> {
    let gpu = Gpu { context };
    let rows = input.rows;
    let valid = gpu.upload_flags(&vec![1; rows])?;
    let hidden = gpu.upload(&input.data)?;
    let (hidden, stack) = forward_stack(
        &gpu,
        blocks,
        (0..blocks.len()).collect(),
        vec![0; blocks.len()],
        &[],
        hidden,
        valid,
        rows,
        rows,
        seq_len,
        rows / seq_len,
        None,
    )?;
    Ok((gpu.matrix(&hidden, rows, input.cols)?, stack))
}

/// The backward half of [`stack_forward`]: accumulates every block's weight
/// and norm gradients and returns `dL/dinput` on the host.
pub(crate) fn stack_backward(
    blocks: &mut [TransformerBlock],
    context: &Arc<GpuContext>,
    stack: &GpuStack,
    grad_output: &Matrix,
) -> Result<Matrix, NetworkError> {
    let gpu = Gpu { context };
    let rows = stack.rows;
    let d_model = grad_output.cols;
    if grad_output.rows != rows {
        return Err(NetworkError::InvalidInput {
            expected: rows,
            actual: grad_output.rows,
        });
    }
    let grad = gpu.upload(&grad_output.data)?;
    // What the final norm's backward would have handed the top block: its own
    // operand copy in whichever precision that block's feed forward reads.
    let grad_act = match stack_operand(&gpu, blocks, blocks.len().checked_sub(1)) {
        Some(narrow) => Some(gpu.narrowed(&grad.slice(..), rows * d_model, narrow)?),
        None => None,
    };
    // Slot 0 is the final norm's, which this stack does not have.
    let mut grad_norms = gpu.zeros(norm_size(blocks, d_model))?;
    let grad = backward_stack(&gpu, blocks, stack, grad, grad_act, &mut grad_norms, None)?;
    let values = gpu.download(&grad_norms)?;
    accumulate_block_norms(blocks, &values, d_model);
    gpu.matrix(&grad, rows, d_model)
}

/// The gradient a norm hands down is a GEMM operand for the layer below it,
/// so the norm writes that operand copy itself. Which precision it wants is
/// the receiving feed forward's; a routed one takes FP32 and narrows the
/// shared expert's operand on its own, so it asks for no copy at all.
fn stack_operand(gpu: &Gpu<'_>, blocks: &[TransformerBlock], index: Option<usize>) -> Option<bool> {
    match blocks.get(index?)?.feed_forward {
        FeedForward::SwiGlu(_) => Some(gpu.context.mixed_precision),
        _ => None,
    }
}

/// Every block from the top down, returning `dL/dinput` of the bottom one.
#[allow(clippy::too_many_arguments)]
fn backward_stack(
    gpu: &Gpu<'_>,
    blocks: &mut [TransformerBlock],
    stack: &GpuStack,
    mut grad_hidden: CudaSlice<f32>,
    mut grad_hidden_act: Option<Act>,
    grad_norms: &mut CudaSlice<f32>,
    mut memory: Option<&mut MemoryGrads<'_>>,
) -> Result<CudaSlice<f32>, NetworkError> {
    // Each pass hands its input gradient to the pass below it, which is not
    // the block below it once blocks loop.
    let schedule = &stack.schedule;
    let Some(&top) = schedule.last() else {
        return Ok(grad_hidden);
    };
    let d_model = blocks[top].d_model();
    let len = stack.rows * d_model;
    // A stack that starts below a routed pass or a fusion makes the top
    // block's operand copy itself.
    if grad_hidden_act.is_none()
        && let Some(narrow) = stack_operand(gpu, blocks, Some(top))
    {
        grad_hidden_act = Some(gpu.narrowed(&grad_hidden.slice(..), len, narrow)?);
    }
    let operands: Vec<_> = (0..schedule.len())
        .map(|pass| {
            stack_operand(
                gpu,
                blocks,
                pass.checked_sub(1).map(|below| schedule[below]),
            )
        })
        .collect();
    let mut latent = latent_start(blocks.len(), d_model);
    let latent_offsets: Vec<_> = blocks
        .iter()
        .map(|block| {
            let offset = latent;
            latent += latent_width(block);
            offset
        })
        .collect();
    let mut frozen_grad: Option<CudaSlice<f32>> = None;
    for (position, (&index, saved)) in schedule.iter().zip(&stack.blocks).enumerate().rev() {
        let block = &mut blocks[index];
        let recomputed;
        let block_cache = match saved {
            Saved::Cache(cache) => cache,
            Saved::Input(input) => {
                let mut states = stack.carried[position].clone();
                // The auxiliary loss was counted on the first pass.
                recomputed = forward_block(
                    gpu,
                    block,
                    input.clone(),
                    &stack.valid,
                    stack.valid_tokens,
                    stack.rows,
                    stack.seq_len,
                    stack.sequences,
                    stack.passes[position],
                    &mut 0.0,
                    states.as_deref_mut(),
                    stack.compact.as_ref(),
                )?
                .1;
                &recomputed
            }
        };
        (grad_hidden, grad_hidden_act) = backward_block(
            gpu,
            block,
            block_cache,
            &grad_hidden,
            grad_hidden_act.as_ref(),
            operands[position],
            stack,
            grad_norms,
            index,
            latent_offsets[index],
        )?;
        // A read-only row's input gradient skips the fusion and the blocks
        // below: its input was the frozen stream.
        if let Some(frozen) = stack
            .compact
            .as_ref()
            .and_then(|compact| compact.frozen.as_ref())
        {
            let rows = frozen.take(gpu, &mut grad_hidden, d_model)?;
            match &mut frozen_grad {
                Some(sum) => gpu.axpby(sum, &rows, frozen.count * d_model, 1.0, 1.0)?,
                None => frozen_grad = Some(rows),
            }
            if let Some(act) = &grad_hidden_act {
                grad_hidden_act =
                    Some(gpu.narrowed(&grad_hidden.slice(..), len, act.is_narrow())?);
            }
        }
        if let Some(Some(saved)) = stack.fused.get(position) {
            let grads = memory
                .as_deref_mut()
                .expect("a fused stack's backward is handed the memory gradients");
            (grad_hidden, grad_hidden_act) =
                fuse_backward(gpu, grads, saved, &grad_hidden, operands[position])?;
        }
    }
    if let (Some(frozen), Some(sum)) = (
        stack
            .compact
            .as_ref()
            .and_then(|compact| compact.frozen.as_ref()),
        frozen_grad,
    ) {
        gpu.scatter(
            &mut grad_hidden,
            &sum,
            &frozen.rows_of,
            frozen.count,
            d_model,
        )?;
    }
    Ok(grad_hidden)
}

/// Adds the downloaded norm-scale gradients to each block's host-resident
/// norm weights.
fn accumulate_block_norms(blocks: &mut [TransformerBlock], values: &[f32], d_model: usize) {
    let at = |slot: usize| &values[slot * d_model..(slot + 1) * d_model];
    let mut latent = latent_start(blocks.len(), d_model);
    for (index, block) in blocks.iter_mut().enumerate() {
        if let Mixer::Mla(mla) = &mut block.mixer {
            let end = latent + mla.config().kv_rank;
            Gpu::accumulate_host_grad(&mut mla.latent_norm.weight, &values[latent..end]);
            latent = end;
        }
        let (attention, feed_forward) = norm_slot(index);
        Gpu::accumulate_host_grad(&mut block.attention_norm.weight, at(attention));
        Gpu::accumulate_host_grad(&mut block.feed_forward_norm.weight, at(feed_forward));
    }
}

/// One decoder block: pre-norm attention, then a pre-norm feed-forward, both
/// residual. `input` is consumed into the cache, which is what the backward
/// pass needs it for.
#[allow(clippy::too_many_arguments)]
fn forward_block(
    gpu: &Gpu<'_>,
    block: &TransformerBlock,
    input: CudaSlice<f32>,
    valid: &CudaSlice<i32>,
    valid_tokens: usize,
    rows: usize,
    seq_len: usize,
    sequences: usize,
    pass: usize,
    auxiliary_loss: &mut f32,
    carry: Option<&mut [MixerState]>,
    compact: Option<&Compact>,
) -> Result<(CudaSlice<f32>, BlockCache), NetworkError> {
    let d_model = block.d_model();
    let holes = compact.is_some_and(|compact| compact.holes);
    let ffn_tokens = compact.map_or(valid_tokens, |compact| compact.count);
    // Every activation here is a GEMM operand or a gather source, so all of
    // them follow the context flag.
    let narrow = gpu.context.mixed_precision;
    let ffn_narrow = narrow;

    let attention_weight = gpu.upload(&block.attention_norm.weight.value.data)?;
    // The residual this norm's branch lands on is the duplicate it writes.
    let (attention_normed, attention_inverse_rms, residual) = gpu.rmsnorm(
        &input,
        &attention_weight.as_view(),
        rows,
        d_model,
        block.attention_norm.eps,
        narrow,
        true,
    )?;
    let mut residual = residual.expect("a norm asked for a duplicate returns one");

    let mixer = forward_mixer(
        gpu,
        block,
        &attention_normed,
        &mut residual,
        valid,
        valid_tokens,
        rows,
        seq_len,
        sequences,
        carry,
        holes,
    )?;
    let residual_scale = block.residual_scale;

    let feed_forward_weight = gpu.upload(&block.feed_forward_norm.weight.value.data)?;
    let (feed_forward_normed, feed_forward_inverse_rms, output) = gpu.rmsnorm(
        &residual,
        &feed_forward_weight.as_view(),
        rows,
        d_model,
        block.feed_forward_norm.eps,
        ffn_narrow,
        true,
    )?;
    let mut output = output.expect("a norm asked for a duplicate returns one");
    // A routed loop pass runs its feed forward on the active rows gathered,
    // and the cache keeps them gathered; the other rows keep their residual.
    let (feed_forward_normed, ffn_rows, ffn_valid, mut gathered) = match compact {
        Some(compact) => {
            let mut normed = gpu.act(ffn_tokens * d_model, ffn_narrow)?;
            // The scale goes unread at `scaled = false`.
            gpu.gather_scaled(
                &mut normed,
                &feed_forward_normed.all(),
                ffn_narrow,
                &compact.rows_of,
                &feed_forward_inverse_rms,
                false,
                ffn_tokens,
                d_model,
            )?;
            let out = gpu.zeros(ffn_tokens * d_model)?;
            (normed, ffn_tokens, &compact.valid, Some(out))
        }
        None => (feed_forward_normed, rows, valid, None),
    };
    let mut branch = match gathered {
        Some(_) => None,
        None => gpu.branch(residual_scale, rows * d_model)?,
    };
    let target = gathered.as_mut().or(branch.as_mut()).unwrap_or(&mut output);
    let feed_forward = match &block.feed_forward {
        FeedForward::SwiGlu(ffn) => FfnCache::Dense(forward_swiglu(
            gpu,
            ffn,
            &feed_forward_normed,
            target,
            ffn_rows,
        )?),
        FeedForward::Gelu(_) => return Err(unsupported("a GELU MLP")),
        FeedForward::Moe(moe) => {
            // The balance loss waits for the pooled load; see forward_stack.
            let (cache, z_loss) = forward_moe(
                gpu,
                moe,
                &feed_forward_normed,
                target,
                ffn_valid,
                ffn_tokens,
                ffn_rows,
                pass,
            )?;
            *auxiliary_loss += z_loss;
            FfnCache::Moe(Box::new(cache))
        }
    };
    gpu.join(&mut output, branch, residual_scale, rows * d_model)?;
    if let (Some(compact), Some(gathered)) = (compact, gathered) {
        let len = ffn_rows * d_model;
        let scaled = gpu.scaled(&gathered, len, residual_scale)?;
        let branch = scaled.as_ref().unwrap_or(&gathered);
        gpu.scatter(&mut output, branch, &compact.rows_of, ffn_rows, d_model)?;
    }

    Ok((
        output,
        BlockCache {
            input,
            attention_weight,
            attention_inverse_rms,
            attention_normed,
            mixer,
            residual,
            feed_forward_weight,
            feed_forward_inverse_rms,
            feed_forward_normed,
            feed_forward,
        },
    ))
}

/// A gated delta layer's carried chunk: it starts from `states` and leaves
/// each sequence's final recurrent state and convolution tail in them, as
/// `GatedDeltaNet::forward_train_carried` does.
// The initial and final states (about 0.75 MiB a sequence at the
// Kaze shape) and the conv tail rows still cross PCIe once per layer and
// chunk; keep them on the device if a profile shows it.
fn gated_delta_carried(
    gdn: &crate::gpu_gated_delta::Gdn<'_>,
    weights: &crate::gpu_gated_delta::DeviceGatedDelta,
    input: &CudaSlice<f32>,
    states: &mut [MixerState],
    valid: CudaSlice<i32>,
    seq_len: usize,
    holes: bool,
) -> Result<crate::gpu_gated_delta::GatedDeltaForward, NetworkError> {
    let config = &weights.config;
    let (heads, dk, dv) = (config.n_heads, config.key_dim, config.value_dim);
    let width = heads * (2 * dk + dv);
    let sequences = states.len();
    let mut carried = states
        .iter_mut()
        .map(|state| match state {
            MixerState::GatedDelta(state) => Ok(state),
            _ => Err(state_mismatch()),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let initial: Vec<f32> = carried
        .iter()
        .flat_map(|state| {
            state
                .heads
                .iter()
                .flat_map(|head| head.data.iter().copied())
        })
        .collect();
    let tail: Vec<f32> = carried
        .iter()
        .flat_map(|state| state.conv_tail.data.iter().copied())
        .collect();
    let gpu = &gdn.gpu;
    let (output, acts) = gdn.forward_carried(
        weights,
        input,
        sequences * seq_len,
        seq_len,
        valid,
        Some(crate::gpu_gated_delta::Carried {
            heads: &initial,
            tail: &tail,
        }),
        holes,
    )?;

    // Only the final state slots and the last valid conv rows come back.
    let stream = &gpu.context.stream;
    let fetch = |source: &CudaSlice<f32>, start: usize, target: &mut [f32]| {
        stream
            .memcpy_dtoh(&source.slice(start..start + target.len()), target)
            .map_err(cuda_err("device to host copy"))
    };
    let flags = gpu.download_signed(&acts.valid)?;
    let (chunks, size) = (seq_len.div_ceil(config.chunk.max(1)), dv * dk);
    for (sequence, state) in carried.iter_mut().enumerate() {
        for (head, matrix) in state.heads.iter_mut().enumerate() {
            let pair = sequence * heads + head;
            fetch(
                &acts.states,
                (pair * (chunks + 1) + chunks) * size,
                &mut matrix.data,
            )?;
        }
        let keep = state.conv_tail.data.len();
        let valid_rows: Vec<usize> = (0..seq_len)
            .filter(|row| flags[sequence * seq_len + row] != 0)
            .collect();
        let mut joined = std::mem::take(&mut state.conv_tail.data);
        for &row in &valid_rows[valid_rows.len().saturating_sub(keep / width)..] {
            let start = joined.len();
            joined.resize(start + width, 0.0);
            fetch(
                &acts.pre,
                (sequence * seq_len + row) * width,
                &mut joined[start..],
            )?;
        }
        state.conv_tail.data = joined.split_off(joined.len() - keep);
        state.len += seq_len;
    }
    Ok((output, acts))
}

/// The mixer half of [`forward_block`]: from the normed input to the branch
/// added onto `residual`, returning what the backward pass reads again.
#[allow(clippy::too_many_arguments)]
fn forward_mixer(
    gpu: &Gpu<'_>,
    block: &TransformerBlock,
    attention_normed: &Act,
    residual: &mut CudaSlice<f32>,
    valid: &CudaSlice<i32>,
    valid_tokens: usize,
    rows: usize,
    seq_len: usize,
    sequences: usize,
    carry: Option<&mut [MixerState]>,
    holes: bool,
) -> Result<MixerCache, NetworkError> {
    let _timer = crate::gpu_transformer::fp8_profile::section(
        &gpu.context.stream,
        match &block.mixer {
            Mixer::Attention(_) => "attn_fwd",
            Mixer::Mla(_) => "mla_fwd",
            Mixer::GatedDelta(_) => "gdn_fwd",
        },
    );
    match &block.mixer {
        Mixer::Attention(attention) => forward_attention(
            gpu,
            attention,
            block.residual_scale,
            attention_normed,
            residual,
            padding(valid, valid_tokens, rows),
            rows,
            seq_len,
            sequences,
            carry.map(|states| (states, valid)),
        )
        .map(MixerCache::Attention),
        Mixer::GatedDelta(layer) => {
            let gdn = gated_delta_gpu(gpu)?;
            // Packed gradient accumulation requires Q/K/V to freeze as a unit.
            let packed = gpu.context.can_fuse_sgd()
                && rows >= 256
                && layer.d_model() >= 512
                && [&layer.query, &layer.key, &layer.value, &layer.output]
                    .iter()
                    .all(|l| !l.weight.is_frozen());
            let weights = if packed {
                let mut weights =
                    crate::gpu_gated_delta::DeviceGatedDelta::from_params(gpu, layer)?;
                weights.cache_intermediates(gpu)?;
                Arc::new(weights)
            } else {
                crate::gpu_transformer::fp8_weights::gated_delta(gpu, layer)?
            };
            // One FP32 copy of the normed input per layer, widened
            // from BF16 under mixed precision, because the layer's kernels
            // are FP32 only; BF16 kernels if a profile ever shows the casts.
            let input = gpu.widened(attention_normed, rows * weights.d_model)?;
            let valid = gpu
                .context
                .stream
                .clone_dtod(valid)
                .map_err(cuda_err("device copy"))?;
            let (output, acts) = match carry {
                Some(states) => {
                    gated_delta_carried(&gdn, &weights, &input, states, valid, seq_len, holes)?
                }
                None => gdn.forward_carried(&weights, &input, rows, seq_len, valid, None, holes)?,
            };
            gpu.axpby(
                residual,
                &output,
                rows * weights.d_model,
                block.residual_scale,
                1.0,
            )?;
            Ok(MixerCache::GatedDelta(Box::new(GatedDeltaCache {
                weights: packed.then_some(weights),
                acts,
            })))
        }
        Mixer::Mla(mla) => crate::gpu_mla::forward(
            gpu,
            mla,
            attention_normed,
            residual,
            padding(valid, valid_tokens, rows),
            rows,
            seq_len,
            sequences,
            block.residual_scale,
            carry,
        )
        .map(|cache| MixerCache::Mla(Box::new(cache))),
    }
}

/// A carried chunk's attention core runs over every sequence's history rows,
/// then its own chunk rows: `before` rows ahead of each chunk, zero-padded at
/// the front where a sequence has fewer. The history is a constant.
pub(crate) struct Joined {
    pub(crate) before: usize,
    /// Each sequence's position of its first chunk row.
    pub(crate) offsets: Vec<usize>,
    /// One flag a joined row: zero on the front padding and on holes.
    pub(crate) valid: CudaSlice<i32>,
    /// The attention output over the joined rows, which the backward reads.
    pub(crate) merged: Act,
}

/// Per sequence, `before` rows of `history` (`[sequences, before,
/// history_width]` on the host, landing at `column`), then the `seq_len`
/// rows of `chunk`: `[sequences, before + seq_len, width]`, zero elsewhere.
#[allow(clippy::too_many_arguments)]
pub(crate) fn join_rows(
    gpu: &Gpu<'_>,
    chunk: &Act,
    history: &[f32],
    before: usize,
    seq_len: usize,
    sequences: usize,
    width: usize,
    column: usize,
    history_width: usize,
) -> Result<Act, NetworkError> {
    let joined_len = before + seq_len;
    let mut joined = gpu.act(sequences * joined_len * width, chunk.is_narrow())?;
    gpu.context
        .stream
        .memset_zeros(joined.destination())
        .map_err(cuda_err("joined rows clear"))?;
    if before > 0 && history_width > 0 {
        let history = gpu.narrowed(&gpu.upload(history)?.as_view(), history.len(), false)?;
        gpu.strided_copy(
            &mut joined,
            (joined_len * width, column, width),
            &history,
            (before * history_width, 0, history_width),
            sequences,
            before,
            history_width,
            false,
        )?;
    }
    gpu.strided_copy(
        &mut joined,
        (joined_len * width, before * width, width),
        chunk,
        (seq_len * width, 0, width),
        sequences,
        seq_len,
        width,
        false,
    )?;
    Ok(joined)
}

/// The chunk rows of a [`join_rows`] buffer.
pub(crate) fn chunk_rows(
    gpu: &Gpu<'_>,
    joined: &Act,
    before: usize,
    seq_len: usize,
    sequences: usize,
    width: usize,
) -> Result<Act, NetworkError> {
    let mut chunk = gpu.act(sequences * seq_len * width, joined.is_narrow())?;
    gpu.strided_copy(
        &mut chunk,
        (seq_len * width, 0, width),
        joined,
        ((before + seq_len) * width, before * width, width),
        sequences,
        seq_len,
        width,
        false,
    )?;
    Ok(chunk)
}

/// [`Gpu::rope`] over sequences of `seq_len` rows, each from its own first
/// position in `offsets`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rope_at(
    gpu: &Gpu<'_>,
    tensor: &mut Act,
    tables: &DeviceRope,
    offsets: &[usize],
    seq_len: usize,
    heads: usize,
    head_dim: usize,
    direction: f32,
    width: usize,
    column: usize,
) -> Result<(), NetworkError> {
    for (sequence, &start) in offsets.iter().enumerate() {
        gpu.rope_from(
            tensor,
            tables,
            seq_len,
            heads,
            head_dim,
            seq_len,
            direction,
            width,
            sequence * seq_len * width + column,
            start,
        )?;
    }
    Ok(())
}

fn state_mismatch() -> NetworkError {
    NetworkError::InvalidConfig("a carried state does not match its layer's mixer".into())
}

/// `valid` when it flags any padding: a batch without any skips the masking.
fn padding(valid: &CudaSlice<i32>, valid_tokens: usize, rows: usize) -> Option<&CudaSlice<i32>> {
    (valid_tokens < rows).then_some(valid)
}

/// The Gated DeltaNet kernels. They run in FP32 only, so under mixed
/// precision the callers widen the BF16 input and the gradient stays FP32
/// ([`MixerCache::grad_narrow`]).
fn gated_delta_gpu<'a>(gpu: &Gpu<'a>) -> Result<crate::gpu_gated_delta::Gdn<'a>, NetworkError> {
    crate::gpu_gated_delta::Gdn::new(gpu.context)
}

/// [`forward_mixer`] for attention.
#[allow(clippy::too_many_arguments)]
fn forward_attention(
    gpu: &Gpu<'_>,
    attention: &crate::attention::MultiHeadAttention,
    residual_scale: f32,
    attention_normed: &Act,
    residual: &mut CudaSlice<f32>,
    padding: Option<&CudaSlice<i32>>,
    rows: usize,
    seq_len: usize,
    sequences: usize,
    carry: Option<(&mut [MixerState], &CudaSlice<i32>)>,
) -> Result<AttentionCache, NetworkError> {
    let d_model = attention.d_model();
    let heads = attention.num_heads();
    let kv_heads = attention.num_kv_heads();
    let head_dim = attention.head_dim();
    let causal = attention.is_causal();
    let query_width = heads * head_dim;
    let narrow = gpu.context.mixed_precision;

    // Query, key and value read the same input and differ only in width, so
    // they are one GEMM against their three weight matrices packed end to end.
    // Every later reader takes a slice of the fused row instead of a buffer of
    // its own, which is why the strides below are `qkv_width` rather than the
    // width of the projection being read.
    let kv_width = kv_heads * head_dim;
    let qkv_width = query_width + 2 * kv_width;
    // Only the fused kernels read a narrow `qkv`; the batched-GEMM fallback
    // below wants FP32, so the projection's output type follows the same
    // choice the attention path does.
    let fused = gpu
        .context
        .flash
        .as_ref()
        .filter(|_| crate::cuda_flash::eligible(gpu.context.mixed_precision, head_dim));
    let qkv_weights = gpu.pack(
        &[&attention.query, &attention.key, &attention.value],
        narrow,
    )?;
    let mut qkv = gpu.act(rows * qkv_width, narrow && fused.is_some())?;
    gpu.linear_packed_act(
        &qkv_weights.all(),
        qkv_width,
        d_model,
        &attention_normed.all(),
        narrow,
        &mut qkv,
        rows,
    )?;
    let key_base = query_width;

    let tables = gpu.rope_tables(&attention.rope)?;
    if seq_len > tables.max_seq_len {
        return Err(NetworkError::SequenceTooLong {
            length: seq_len,
            max_seq_len: tables.max_seq_len,
        });
    }
    let (qkv, log_sum_exp, merged, joined) = match carry {
        Some((states, valid)) => attend_carried(
            gpu, attention, fused, qkv, &tables, states, valid, seq_len, sequences,
        )?,
        None => {
            gpu.rope(
                &mut qkv, &tables, rows, heads, head_dim, seq_len, 1.0, qkv_width, 0,
            )?;
            gpu.rope(
                &mut qkv, &tables, rows, kv_heads, head_dim, seq_len, 1.0, qkv_width, key_base,
            )?;
            let mask = FlashMask {
                valid: padding,
                window: attention.window().unwrap_or(0),
            };
            let (log_sum_exp, merged) = attend(
                gpu, fused, &qkv, rows, seq_len, sequences, heads, kv_heads, head_dim, causal,
                narrow, mask,
            )?;
            (qkv, log_sum_exp, merged, None)
        }
    };

    // The residual add is the output projection's GEMM with beta = 1 over the
    // duplicate the norm above left behind, so it costs no extra kernel.
    let output_weight = gpu.pack(&[&attention.output], merged.is_narrow())?;
    let mut branch = gpu.branch(residual_scale, rows * d_model)?;
    gpu.linear_packed(
        &output_weight.all(),
        d_model,
        query_width,
        &merged.all(),
        merged.is_narrow(),
        branch.as_mut().unwrap_or(&mut *residual),
        rows,
        1.0,
    )?;
    gpu.join(&mut *residual, branch, residual_scale, rows * d_model)?;
    Ok(AttentionCache {
        qkv,
        qkv_weights,
        log_sum_exp,
        merged,
        output_weight,
        joined,
    })
}

/// The attention core of a carried chunk: RoPE from each sequence's own
/// position, then causal attention over its history (the [`KvCache`] of
/// `states`, keys and values on the host) joined ahead of the chunk, and the
/// chunk's keys and values appended to `states`. Returns the joined `qkv`,
/// its log-sum-exp, the chunk's merged heads and the joined layout.
///
/// [`KvCache`]: crate::attention::KvCache
// The history goes up and the chunk's keys come down once per
// layer and chunk; keep the caches on the device if a profile shows it.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn attend_carried(
    gpu: &Gpu<'_>,
    attention: &crate::attention::MultiHeadAttention,
    fused: Option<&crate::cuda_flash::FlashKernels>,
    mut qkv: Act,
    tables: &DeviceRope,
    states: &mut [MixerState],
    valid: &CudaSlice<i32>,
    seq_len: usize,
    sequences: usize,
) -> Result<(Act, CudaSlice<f32>, Act, Option<Joined>), NetworkError> {
    let (heads, kv_heads, head_dim) = (
        attention.num_heads(),
        attention.num_kv_heads(),
        attention.head_dim(),
    );
    let (query_width, kv_width) = (heads * head_dim, kv_heads * head_dim);
    let qkv_width = query_width + 2 * kv_width;
    let caches = states
        .iter_mut()
        .map(|state| match state {
            MixerState::Attention(cache) => Ok(cache),
            _ => Err(state_mismatch()),
        })
        .collect::<Result<Vec<_>, _>>()?;
    if caches.len() != sequences || !attention.is_causal() {
        return Err(NetworkError::InvalidConfig(
            "a carried chunk needs a causal layer and one state per sequence".into(),
        ));
    }
    let offsets: Vec<usize> = caches.iter().map(|cache| cache.len()).collect();
    for (column, heads) in [(0, heads), (query_width, kv_heads)] {
        rope_at(
            gpu, &mut qkv, tables, &offsets, seq_len, heads, head_dim, 1.0, qkv_width, column,
        )?;
    }

    let flags = gpu.download_signed(valid)?;
    // One joined row per position since the window's cut, so the window
    // mask counts positions; a position without an entry is masked.
    let kept = |cache: &crate::attention::KvCache| cache.len() - cache.dropped();
    let before = caches.iter().map(|cache| kept(cache)).max().unwrap_or(0);
    let joined_len = before + seq_len;
    let mut history = vec![0.0; sequences * before * 2 * kv_width];
    let mut joined_flags = vec![0; sequences * joined_len];
    for (sequence, cache) in caches.iter().enumerate() {
        let pad = before - kept(cache);
        for (entry, &position) in cache.positions().iter().enumerate() {
            let row = pad + position - cache.dropped();
            let at = (sequence * before + row) * 2 * kv_width;
            history[at..at + kv_width]
                .copy_from_slice(&cache.keys()[entry * kv_width..][..kv_width]);
            history[at + kv_width..at + 2 * kv_width]
                .copy_from_slice(&cache.values()[entry * kv_width..][..kv_width]);
            joined_flags[sequence * joined_len + row] = 1;
        }
        joined_flags[sequence * joined_len + before..][..seq_len]
            .copy_from_slice(&flags[sequence * seq_len..][..seq_len]);
    }
    let joined_qkv = join_rows(
        gpu,
        &qkv,
        &history,
        before,
        seq_len,
        sequences,
        qkv_width,
        query_width,
        2 * kv_width,
    )?;
    let joined_valid = gpu.upload_flags(&joined_flags)?;
    let mask = FlashMask {
        valid: Some(&joined_valid),
        window: attention.window().unwrap_or(0),
    };
    let (log_sum_exp, joined_merged) = attend(
        gpu,
        fused,
        &joined_qkv,
        sequences * joined_len,
        joined_len,
        sequences,
        heads,
        kv_heads,
        head_dim,
        true,
        gpu.context.mixed_precision,
        mask,
    )?;
    let merged = chunk_rows(gpu, &joined_merged, before, seq_len, sequences, query_width)?;

    let rows = gpu.download(&gpu.widened(&qkv, sequences * seq_len * qkv_width)?)?;
    for (sequence, cache) in caches.into_iter().enumerate() {
        let part = |column: usize| {
            let data = (0..seq_len)
                .flat_map(|row| {
                    &rows[((sequence * seq_len + row) * qkv_width + column)..][..kv_width]
                })
                .copied()
                .collect();
            Matrix::from_vec(seq_len, kv_width, data)
        };
        let invalid: Vec<usize> = (0..seq_len)
            .filter(|&row| flags[sequence * seq_len + row] == 0)
            .collect();
        cache.append_chunk(
            &part(query_width),
            &part(query_width + kv_width),
            &invalid,
            attention.window(),
        )?;
    }
    Ok((
        joined_qkv,
        log_sum_exp,
        merged,
        Some(Joined {
            before,
            offsets,
            valid: joined_valid,
            merged: joined_merged,
        }),
    ))
}

/// The attention core over a `[Q | K | V]` buffer of `rows` rows, RoPE already
/// applied: the per-query log-sum-exp and the merged heads. `fused` decides the
/// path, and `qkv` must be narrow exactly when it is `Some` under `narrow`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend(
    gpu: &Gpu<'_>,
    fused: Option<&crate::cuda_flash::FlashKernels>,
    qkv: &Act,
    rows: usize,
    seq_len: usize,
    sequences: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    causal: bool,
    narrow: bool,
    mask: FlashMask<'_>,
) -> Result<(CudaSlice<f32>, Act), NetworkError> {
    // Attention, one of two ways. The fused kernel keeps the scores in
    // registers and never writes the `[seq_len, seq_len]` matrix at all; the
    // three-kernel path below writes it, reads it back for the softmax and
    // reads it a third time for the value matmul, which profiling put at 21.3%
    // of GPU time. Both produce the same `merged` and `log_sum_exp`.
    let group = heads / kv_heads;
    let query_width = heads * head_dim;
    let kv_width = kv_heads * head_dim;
    let qkv_width = query_width + 2 * kv_width;
    let key_base = query_width;
    let value_base = query_width + kv_width;
    let scale = (head_dim as f32).sqrt().recip();
    let shape = FlashShape {
        rows,
        seq_len,
        kv_len: seq_len,
        sequences,
        heads,
        group,
        qkv_width,
        kv_width: qkv_width,
        query_width,
        key_base,
        value_base,
        causal,
    };
    let mut log_sum_exp = gpu.uninit(heads * rows)?;
    // Only the fused kernel knows how to write a narrow `merged`; the batched
    // GEMM the fallback path ends with produces FP32.
    let mut merged = gpu.act(rows * query_width, narrow && fused.is_some())?;
    if let Some(flash) = fused {
        gpu.flash_attention_masked(
            flash,
            qkv,
            qkv,
            &mut merged,
            &mut log_sum_exp,
            shape,
            scale,
            mask,
        )?;
    } else {
        let mut wide_merged = merged.wide_mut();
        let qkv = qkv.wide();
        let block_size = seq_len * seq_len;
        let mut probabilities = gpu.uninit(heads * sequences * block_size)?;
        for head in 0..heads {
            let kv_base = (head / group) * head_dim;
            let query = qkv.slice(head * head_dim..);
            let key = qkv.slice(key_base + kv_base..);
            let mut scores = probabilities.slice_mut(head * sequences * block_size..);
            gemm_rhs_transposed_batched(
                gpu.context,
                &query,
                qkv_width,
                &key,
                qkv_width,
                &mut scores,
                seq_len,
                seq_len,
                seq_len,
                head_dim,
                scale,
                0.0,
                sequences,
                seq_len * qkv_width,
                seq_len * qkv_width,
                block_size,
            )?;
        }
        let score_rows = heads * sequences * seq_len;
        gpu.attention_mask(
            &mut probabilities,
            None,
            mask,
            score_rows,
            seq_len,
            seq_len,
            sequences,
            0,
        )?;
        gpu.softmax_lse(
            &mut probabilities,
            &mut log_sum_exp,
            score_rows,
            seq_len,
            causal,
        )?;
        gpu.attention_mask(
            &mut probabilities,
            Some(&mut log_sum_exp),
            mask,
            score_rows,
            seq_len,
            seq_len,
            sequences,
            0,
        )?;
        for head in 0..heads {
            let kv_base = (head / group) * head_dim;
            let head_probabilities = probabilities.slice(head * sequences * block_size..);
            let value = qkv.slice(value_base + kv_base..);
            let mut head_merged = wide_merged.slice_mut(head * head_dim..);
            gemm_plain_batched(
                gpu.context,
                &head_probabilities,
                seq_len,
                &value,
                qkv_width,
                &mut head_merged,
                query_width,
                seq_len,
                head_dim,
                seq_len,
                1.0,
                0.0,
                sequences,
                block_size,
                seq_len * qkv_width,
                seq_len * query_width,
            )?;
        }
    }

    Ok((log_sum_exp, merged))
}

/// `out += down(silu(gate(x)) * up(x))`.
pub(crate) fn forward_swiglu(
    gpu: &Gpu<'_>,
    ffn: &SwiGlu,
    input: &Act,
    out: &mut CudaSlice<f32>,
    rows: usize,
) -> Result<SwiGluCache, NetworkError> {
    let _timer = crate::gpu_transformer::fp8_profile::section(&gpu.context.stream, "ffn_fwd");
    let width = ffn.d_ff();
    let inner = ffn.d_model();
    let narrow = input.is_narrow();
    // `decode_pack` is `pack_gate_up` and `pack_down` outside an int8 decode.
    let weights = crate::gpu_transformer::fp8_weights::pack(
        gpu.context,
        (std::ptr::from_ref(&ffn.gate) as usize, 2, narrow),
        || gpu.decode_pack(&[&ffn.gate, &ffn.up], narrow),
    )?;
    let (gate_up, hidden) = if narrow
        && weights.scales.is_none()
        && crate::gpu_transformer::spark_fp8::compact_ffn(gpu.context, rows, inner, width)
    {
        let mut gate_up = gpu.uninit_bf16(rows * 2 * width)?;
        act_rhs_transposed(
            gpu.context,
            &input.all(),
            inner,
            &weights.all(),
            inner,
            true,
            true,
            &mut gate_up,
            2 * width,
            rows,
            2 * width,
            inner,
            1.0,
            0.0,
        )?;
        let (hidden, peak) = gpu.swiglu_peak(&gate_up, None, rows)?;
        (GateUp::Compact(gate_up, peak), hidden)
    } else if narrow
        && gpu.context.bf16_swiglu
        && gpu.context.can_fuse_sgd()
        && width.is_multiple_of(4)
        && weights.scales.is_none()
        && rows >= 256
    {
        let mut pair = gpu.act(rows * 2 * width, true)?;
        gpu.linear_packed_act(
            &weights.all(),
            2 * width,
            inner,
            &input.all(),
            true,
            &mut pair,
            rows,
        )?;
        let mut hidden = gpu.act(rows * width, true)?;
        unsafe {
            gpu.context
                .stream
                .launch_builder(&gpu.context.model.swiglu_bf16)
                .arg(hidden.destination())
                .arg(&pair.bytes)
                .arg(&(rows as i32))
                .arg(&((width / 4) as i32))
                .launch(cfg(rows * width / 4))
                .map_err(cuda_err("BF16 SwiGLU"))?;
        }
        (GateUp::Bf16(pair), hidden)
    } else {
        let mut gate_up = gpu.uninit(rows * 2 * width)?;
        gpu.project(
            &weights,
            2 * width,
            inner,
            &input.all(),
            narrow,
            &mut gate_up.slice_mut(..),
            rows,
            0.0,
        )?;
        let hidden = gpu.swiglu(&gate_up, rows, width, narrow)?;
        (GateUp::Full(gate_up), hidden)
    };
    let down = crate::gpu_transformer::fp8_weights::pack(
        gpu.context,
        (std::ptr::from_ref(&ffn.down) as usize, 1, narrow),
        || gpu.decode_pack(&[&ffn.down], narrow),
    )?;
    let projected = if let GateUp::Compact(_, peak) = &gate_up {
        down.scales.is_none()
            && crate::gpu_transformer::spark_fp8::project_hidden(
                gpu.context,
                &down.all(),
                &hidden.all(),
                peak,
                out,
                rows,
            )?
    } else {
        false
    };
    if !projected {
        gpu.project(
            &down,
            inner,
            width,
            &hidden.all(),
            narrow,
            &mut out.slice_mut(..),
            rows,
            1.0,
        )?;
    }
    Ok(SwiGluCache {
        gate_up,
        hidden,
        weights,
        down: Some(down),
    })
}

/// The router's logits, softmax and top-k: each row's probabilities and
/// log-sum-exp, and its `top_k` experts with their renormalized gates (`-1`
/// and `0` for a padding row), all left on the device.
#[allow(clippy::type_complexity)]
fn route(
    gpu: &Gpu<'_>,
    moe: &MoeLayer,
    input: &Act,
    valid: &CudaSlice<i32>,
    rows: usize,
    pass: usize,
) -> Result<
    (
        CudaSlice<f32>,
        CudaSlice<f32>,
        CudaSlice<i32>,
        CudaSlice<f32>,
    ),
    NetworkError,
> {
    let experts = moe.config.num_experts;
    let top_k = moe.config.experts_per_token;
    let d_model = moe.d_model();
    let narrow = input.is_narrow();
    let router = gpu.decode_pack(&[moe.router.pass(pass)], narrow)?;
    let mut logits = gpu.uninit(rows * experts)?;
    gpu.project(
        &router,
        experts,
        d_model,
        &input.all(),
        narrow,
        &mut logits.slice_mut(..),
        rows,
        0.0,
    )?;
    let mut probabilities = gpu.zeros(rows * experts)?;
    let mut log_sum_exp = gpu.zeros(rows)?;
    unsafe {
        gpu.context
            .stream
            .launch_builder(&gpu.context.model.softmax_lse)
            .arg(&mut probabilities)
            .arg(&mut log_sum_exp)
            .arg(&logits)
            .arg(&(rows as i32))
            .arg(&(experts as i32))
            .launch(cfg(rows))
            .map_err(cuda_err("router softmax kernel"))?;
    }

    let mut expert_of = gpu
        .context
        .stream
        .alloc_zeros::<i32>(rows * top_k)
        .map_err(cuda_err("device allocation"))?;
    let mut gate_of = gpu.zeros(rows * top_k)?;
    unsafe {
        gpu.context
            .stream
            .launch_builder(&gpu.context.model.topk_gate)
            .arg(&mut expert_of)
            .arg(&mut gate_of)
            .arg(&probabilities)
            .arg(valid)
            .arg(&(rows as i32))
            .arg(&(experts as i32))
            .arg(&(top_k as i32))
            .launch(cfg(rows))
            .map_err(cuda_err("router top-k kernel"))?;
    }
    Ok((probabilities, log_sum_exp, expert_of, gate_of))
}

/// The routed feed-forward of a decode step, without the host round trip.
///
/// [`forward_moe`] downloads the routing to shape one GEMM per expert, which
/// stalls the stream once a layer. Here two GEMV kernels read each slot's
/// expert index on the device instead: one gate/up row per slot, then the down
/// product summed over a token's slots with their gates. Only the chosen
/// experts' weights are read. The auxiliary losses are skipped; decode does
/// not train. Int8 packs read the bytes with `gemv_routed_q8` when both
/// widths are a multiple of 16, the kernel's load; otherwise they keep
/// [`forward_moe`].
fn decode_moe(
    gpu: &Gpu<'_>,
    moe: &MoeLayer,
    input: &Act,
    out: &mut CudaSlice<f32>,
    valid: &CudaSlice<i32>,
    rows: usize,
    pass: usize,
) -> Result<(), NetworkError> {
    let top_k = moe.config.experts_per_token;
    let d_model = moe.d_model();
    let width = moe.config.d_ff;
    let narrow = input.is_narrow();
    let (_, _, expert_of, gate_of) = route(gpu, moe, input, valid, rows, pass)?;
    let slots = rows * top_k;

    let gate_up_weights = gpu.pack_gate_up(moe.experts.iter(), narrow)?;
    let mut gate_up = gpu.uninit(slots * 2 * width)?;
    let routed_gemv = |weights: &Act,
                       x: &CudaView<'_, u8>,
                       y: &mut CudaSlice<f32>,
                       gated: bool,
                       outs: usize,
                       per: usize,
                       x_div: usize,
                       units: usize,
                       inner: usize,
                       beta: f32| unsafe {
        let kernels = &gpu.context.model;
        let mut launch = match &weights.scales {
            Some(scales) => {
                let mut launch = gpu.context.stream.launch_builder(&kernels.gemv_routed_q8);
                launch.arg(&weights.bytes).arg(scales);
                launch
            }
            None => {
                let mut launch = gpu.context.stream.launch_builder(&kernels.gemv_routed);
                launch.arg(&weights.bytes);
                launch
            }
        };
        launch
            .arg(x)
            .arg(&i32::from(narrow))
            .arg(y)
            .arg(&expert_of)
            .arg(&gate_of)
            .arg(&i32::from(gated))
            .arg(&(outs as i32))
            .arg(&(per as i32))
            .arg(&(x_div as i32))
            .arg(&(units as i32))
            .arg(&(inner as i32))
            .arg(&beta)
            .launch(warp_each(outs * units))
            .map(|_| ())
            .map_err(cuda_err("routed expert GEMV kernel"))
    };
    routed_gemv(
        &gate_up_weights,
        &input.all(),
        &mut gate_up,
        false,
        slots,
        1,
        top_k,
        2 * width,
        d_model,
        0.0,
    )?;
    let hidden = gpu.swiglu(&gate_up, slots, width, narrow)?;
    let down_weights = gpu.pack_down(moe.experts.iter(), narrow)?;
    routed_gemv(
        &down_weights,
        &hidden.all(),
        out,
        true,
        rows,
        top_k,
        1,
        d_model,
        width,
        1.0,
    )?;
    if let Some(module) = &moe.shared {
        forward_swiglu(gpu, module, input, out, rows)?;
    }
    Ok(())
}

#[cfg(test)]
thread_local! {
    /// Tests set this to run the routed experts one GEMM per expert, the path
    /// the grouped one is checked against. Per thread, as tests run in
    /// parallel.
    pub(crate) static PER_EXPERT_GEMMS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };

    /// How many routed layer passes took the grouped GEMMs on this thread, so
    /// a test can tell they ran without counting other tests' passes.
    pub(crate) static GROUPED_PASSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Whether a routed layer runs each projection as one grouped GEMM over all
/// its experts instead of one GEMM per expert: BF16 operands with an FP32
/// accumulator (what the grouped entry point takes), plain packed weights
/// and no adapters, and few rows per expert. Anything else keeps the
/// per-expert GEMMs.
///
/// The row limit is two `bench_kaze` points on the 3060
/// (`docs/baseline.md`): grouped wins 3% at 256 rows an expert (1 x 1024)
/// and loses 3% at 2048 (4 x 2048), where launches are cheap next to the
/// GEMMs and the BF16 result's extra widening pass shows. Re-measure on a
/// faster card, where launch gaps weigh more.
fn grouped_experts(
    gpu: &Gpu<'_>,
    moe: &MoeLayer,
    narrow: bool,
    routed: usize,
    weights: &[&Act],
) -> bool {
    #[cfg(test)]
    if PER_EXPERT_GEMMS.get() {
        return false;
    }
    let grouped = narrow
        && routed <= GROUPED_ROWS_PER_EXPERT * moe.experts.len()
        && !gpu.context.half_accumulate
        && weights.iter().all(|weight| weight.scales.is_none())
        && moe.experts.iter().all(|expert| {
            expert.gate.lora.is_none() && expert.up.lora.is_none() && expert.down.lora.is_none()
        });
    #[cfg(test)]
    if grouped {
        GROUPED_PASSES.set(GROUPED_PASSES.get() + 1);
    }
    grouped
}

/// Mean routed rows an expert at or under which the grouped GEMMs run.
const GROUPED_ROWS_PER_EXPERT: usize = 512;

/// One grouped-GEMM problem per expert that has tokens, from
/// `problem(expert, first_row, rows)`.
fn expert_problems(
    counts: &[usize],
    offsets: &[usize],
    problem: impl Fn(usize, usize, usize) -> GroupedProblem,
) -> Vec<GroupedProblem> {
    (0..counts.len())
        .filter(|&expert| counts[expert] > 0)
        .map(|expert| problem(expert, offsets[expert], counts[expert]))
        .collect()
}

fn bf16_bytes(elements: usize) -> u64 {
    (elements * 2) as u64
}

/// The FP32 copy of a `len`-element BF16 result that the problems
/// `problems(c)` write at device address `c`, in one grouped launch.
fn grouped_widened(
    gpu: &Gpu<'_>,
    len: usize,
    problems: impl FnOnce(u64) -> Vec<GroupedProblem>,
) -> Result<CudaSlice<f32>, NetworkError> {
    let mut out = gpu.act(len, true)?;
    {
        let (c, _c) = out.bytes.device_ptr_mut(&gpu.context.stream);
        unsafe { grouped_gemm(gpu.context, &problems(c))? };
    }
    gpu.widened(&out, len)
}

/// The routed feed-forward.
///
/// The router's softmax, top-k and gate renormalization are one kernel each.
/// The routing table then comes back to the host once, so the per-expert token
/// counts can shape the expert GEMMs, and the tokens are gathered into one
/// contiguous buffer grouped by expert: three GEMMs per non-empty expert for
/// the whole batch, not three per expert per sequence.
#[allow(clippy::too_many_arguments)]
fn forward_moe(
    gpu: &Gpu<'_>,
    moe: &MoeLayer,
    input: &Act,
    out: &mut CudaSlice<f32>,
    valid: &CudaSlice<i32>,
    valid_tokens: usize,
    rows: usize,
    pass: usize,
) -> Result<(MoeGpuCache, f32), NetworkError> {
    let experts = moe.config.num_experts;
    let top_k = moe.config.experts_per_token;
    let d_model = moe.d_model();
    let width = moe.config.d_ff;

    let narrow = input.is_narrow();
    let (probabilities, log_sum_exp, expert_of, gate_of) =
        route(gpu, moe, input, valid, rows, pass)?;

    // The one deliberate round trip: cuBLAS needs each expert's token count on
    // the host to shape its GEMM, grouped or not.
    // One download per routed layer stays; a device-side tile list
    // and a hand-written grouped GEMM (RustingStrata's prefill) would drop it
    // if the profile shows the sync matters on a faster card.
    let assigned = gpu.download_signed(&expert_of)?;
    let gates_host = gpu.download(&gate_of)?;

    let mut counts = vec![0usize; experts];
    for &expert in &assigned {
        if expert >= 0 {
            counts[expert as usize] += 1;
        }
    }
    let mut offsets = Vec::with_capacity(experts);
    let mut routed = 0;
    for &count in &counts {
        offsets.push(routed);
        routed += count;
    }

    let mut cursor = offsets.clone();
    let mut token_host = vec![0u32; routed.max(1)];
    let mut slot_host = vec![0u32; routed.max(1)];
    let mut gate_host = vec![0f32; routed.max(1)];
    for (slot, &expert) in assigned.iter().enumerate() {
        if expert < 0 {
            continue;
        }
        let position = &mut cursor[expert as usize];
        token_host[*position] = (slot / top_k) as u32;
        slot_host[*position] = slot as u32;
        gate_host[*position] = gates_host[slot];
        *position += 1;
    }

    let token_of = gpu.upload_indices(&token_host)?;
    let slot_of = gpu.upload_indices(&slot_host)?;
    let gates = gpu.upload(&gate_host)?;

    // Every one of these is written in full before it is read: `gather` and
    // `gather_scaled` touch every routed row, and the per-expert loops
    // partition the routed rows between them with `beta = 0` on the first
    // write of each slice.
    let mut gathered = gpu.act(routed * d_model, narrow)?;
    if routed > 0 {
        gpu.gather_scaled(
            &mut gathered,
            &input.all(),
            narrow,
            &token_of,
            &gates,
            false,
            routed,
            d_model,
        )?;
    }

    let expert_weights = gpu.pack_gate_up(moe.experts.iter(), narrow)?;
    let down_weights = gpu.pack_down(moe.experts.iter(), narrow)?;
    let grouped = grouped_experts(gpu, moe, narrow, routed, &[&expert_weights, &down_weights]);
    let mut gate_up = if grouped {
        let stream = &gpu.context.stream;
        let (w, _w) = expert_weights.bytes.device_ptr(stream);
        let (x, _x) = gathered.bytes.device_ptr(stream);
        grouped_widened(gpu, routed * 2 * width, |c| {
            expert_problems(&counts, &offsets, |expert, offset, count| GroupedProblem {
                transa: cublasOperation_t::CUBLAS_OP_T,
                transb: cublasOperation_t::CUBLAS_OP_N,
                m: 2 * width,
                n: count,
                k: d_model,
                a: w + bf16_bytes(expert * 2 * width * d_model),
                lda: d_model,
                b: x + bf16_bytes(offset * d_model),
                ldb: d_model,
                c: c + bf16_bytes(offset * 2 * width),
                ldc: 2 * width,
            })
        })?
    } else {
        gpu.uninit(routed * 2 * width)?
    };
    for (expert, _) in moe.experts.iter().enumerate().filter(|_| !grouped) {
        let count = counts[expert];
        if count == 0 {
            continue;
        }
        let rows_in = gathered.at(offsets[expert] * d_model);
        let mut out = gate_up.slice_mut(offsets[expert] * 2 * width..);
        gpu.project_at(
            &expert_weights,
            expert * 2 * width,
            2 * width,
            d_model,
            &rows_in,
            narrow,
            &mut out,
            count,
            0.0,
        )?;
    }
    let hidden = gpu.swiglu(&gate_up, routed, width, narrow)?;

    let mut expert_output = if grouped {
        let stream = &gpu.context.stream;
        let (w, _w) = down_weights.bytes.device_ptr(stream);
        let (x, _x) = hidden.bytes.device_ptr(stream);
        grouped_widened(gpu, routed * d_model, |c| {
            expert_problems(&counts, &offsets, |expert, offset, count| GroupedProblem {
                transa: cublasOperation_t::CUBLAS_OP_T,
                transb: cublasOperation_t::CUBLAS_OP_N,
                m: d_model,
                n: count,
                k: width,
                a: w + bf16_bytes(expert * d_model * width),
                lda: width,
                b: x + bf16_bytes(offset * width),
                ldb: width,
                c: c + bf16_bytes(offset * d_model),
                ldc: d_model,
            })
        })?
    } else {
        gpu.uninit(routed * d_model)?
    };
    for (expert, _) in moe.experts.iter().enumerate().filter(|_| !grouped) {
        let count = counts[expert];
        if count == 0 {
            continue;
        }
        let rows_in = hidden.at(offsets[expert] * width);
        let mut rows_out = expert_output.slice_mut(offsets[expert] * d_model..);
        gpu.project_at(
            &down_weights,
            expert * d_model,
            d_model,
            width,
            &rows_in,
            narrow,
            &mut rows_out,
            count,
            0.0,
        )?;
    }
    if routed > 0 {
        gpu.scatter_scaled(out, &expert_output, &token_of, &gates, routed, d_model)?;
    }

    let shared = match &moe.shared {
        Some(module) => Some(forward_swiglu(gpu, module, input, out, rows)?),
        None => None,
    };

    // One download of `num_experts + 1` floats carries both auxiliary losses:
    // the per-expert probability mass, and the summed squared log-sum-exp.
    let mut sums = gpu.zeros(experts + 1)?;
    unsafe {
        gpu.context
            .stream
            .launch_builder(&gpu.context.model.stats)
            .arg(&mut sums)
            .arg(&probabilities)
            .arg(&log_sum_exp)
            .arg(valid)
            .arg(&(rows as i32))
            .arg(&(experts as i32))
            .launch(cfg(rows))
            .map_err(cuda_err("MoE statistics kernel"))?;
    }
    let sums = gpu.download(&sums)?;

    // The z-loss is per pass; the balance loss pools the passes' load, so the
    // caller adds it from `counts` and `mass`.
    let z_loss = if valid_tokens > 0 {
        moe.config.router_z_loss_weight * sums[experts] / valid_tokens as f32
    } else {
        0.0
    };

    Ok((
        MoeGpuCache {
            probabilities,
            log_sum_exp,
            expert_of,
            token_of,
            slot_of,
            gates,
            offsets,
            counts,
            routed,
            pass,
            mass: sums[..experts].to_vec(),
            input: gathered,
            expert: SwiGluCache {
                gate_up: GateUp::Full(gate_up),
                hidden,
                weights: expert_weights,
                down: Some(down_weights),
            },
            output: expert_output,
            shared,
        },
        z_loss,
    ))
}

/// Device-resident backward pass.
///
/// `grad_logits` arrives from the host loss and every gradient produced here
/// stays on the device, except the RMSNorm scales, which are host-owned so that
/// cached decode keeps working.
pub(crate) fn backward(
    model: &mut TransformerLm,
    context: &Arc<GpuContext>,
    cache: &GpuCache,
    grad_logits: &Matrix,
) -> Result<Matrix, NetworkError> {
    let gpu = Gpu { context };
    let rows = cache.stack.rows;
    let d_model = model.config.d_model;

    if grad_logits.rows != rows {
        return Err(NetworkError::InvalidInput {
            expected: rows,
            actual: grad_logits.rows,
        });
    }

    let upstream = gpu.upload(&grad_logits.data)?;
    let mut grad_final = gpu.zeros(rows * d_model)?;
    {
        // Tied weights land in the same gradient buffer the embedding scatter
        // writes to at the end, which is what tying means.
        let head = head_of_mut(model)?;
        gpu.linear_backward_input(head, &upstream, &mut grad_final, rows, 0.0)?;
        gpu.accumulate_weight_grad(head, &upstream, &cache.final_output.wide(), rows)?;
    }

    backward_from_final(
        model,
        context,
        cache,
        cache.memory.as_ref(),
        &grad_final,
        None,
        None,
    )
}

/// Forward, loss and backward with the logits never leaving the device.
///
/// The `[rows, vocab_size]` logits dominate a training step: at batch 256 and
/// sequence 128 over a 32k vocabulary they are 4 GiB, and the host loss paid
/// for them four times over - a 4 GiB download, a 4 GiB host allocation, a
/// single-threaded softmax over a billion elements, and a 4 GiB upload. On an
/// RTX 3060 that was 86% of the step while the GPU sat idle.
///
/// Here the head runs one chunk of rows at a time. Each chunk's logits are
/// turned into their own gradient in place by `ce_loss_grad` and consumed by
/// the head's backward before the next chunk is produced, so the peak cost is
/// one chunk rather than the whole matrix, and nothing crosses the bus except
/// the row targets going out and one loss scalar coming back. Capping the
/// chunk instead of the batch is also what lets a large batch run at all: the
/// full logits for batch 1024 do not fit in 12 GiB, one chunk always does.
///
/// Returns the mean language-modelling loss and the summed auxiliary losses,
/// the LM head's z-loss among them. The LM and z gradients use
/// `gradient_targets` so fragments can share an update-wide denominator.
#[allow(clippy::too_many_arguments)]
pub(crate) fn train_step(
    model: &mut TransformerLm,
    context: &Arc<GpuContext>,
    batch: &TokenBatch,
    mtp: bool,
    memory: Option<&Matrix>,
    carry: Option<&mut [Vec<MixerState>]>,
    gradient_targets: usize,
    prefetch: Option<&mut crate::multi_gpu::pipeline::Window<'_>>,
) -> Result<(f32, f32, f32, Matrix), NetworkError> {
    let vocab = model.embedding.vocab_size();
    let predicted = batch.predicted();
    if predicted == 0 {
        return Err(NetworkError::InvalidConfig(
            "a causal language-modelling loss needs at least two tokens".into(),
        ));
    }
    // The kernel carries targets as `int`, and -1 marks a row that predicts
    // nothing, so a vocabulary that does not fit in a positive `i32` is
    // refused rather than silently aliased onto that marker.
    if vocab > i32::MAX as usize {
        return Err(NetworkError::InvalidConfig(format!(
            "the device loss supports vocabularies up to {}, got {vocab}",
            i32::MAX
        )));
    }
    let targets = causal_targets(batch, vocab)?;

    let forward = crate::gpu_transformer::fp8_profile::section(&context.stream, "forward");
    let mut cache = forward_hidden(model, context, batch, memory, true, carry)?;
    drop(forward);
    let gpu = Gpu { context };
    let rows = cache.stack.rows;
    let pass = if mtp {
        mtp_forward(model, &gpu, batch, &cache)?
    } else {
        None
    };

    let targets = gpu.upload_signed(&targets)?;
    // [cross-entropy, z-loss], both summed over the predicted rows.
    let mut loss = gpu.zeros(2)?;
    // One per MTP depth, whose z-loss slot stays 0: the host head has none.
    let mut mtp_losses = Vec::new();
    let logit_bytes = if gpu.context.mixed_precision { 2 } else { 4 };
    let chunk = head_chunk_rows(rows, vocab, logit_bytes);

    let factors: Vec<_> = pass
        .iter()
        .flat_map(|p| p.depths.iter().enumerate())
        .map(|(i, d)| model.horizon_factor(i + 1, predicted, d.predicted))
        .collect();
    let (grad_final, grad_depths) = {
        let _timer = crate::gpu_transformer::fp8_profile::section(&context.stream, "lm_head");
        let z_loss = model.z_loss;
        let head = head_of_mut(model)?;
        let mut reduced = gpu
            .context
            .mixed_precision
            .then(|| HeadBf16::new(&gpu, head, chunk))
            .transpose()?;
        let mut heads = HeadPass {
            gpu: &gpu,
            head,
            reduced: &mut reduced,
            rows,
            chunk,
        };
        let grad_final = heads.run(
            &cache.final_output,
            &targets,
            &mut loss,
            1.0 / gradient_targets as f32,
            z_loss,
        )?;
        let mut grad_depths = Vec::new();
        if let Some(pass) = &pass {
            for depth in &pass.depths {
                let mut depth_loss = gpu.zeros(2)?;
                grad_depths.push(heads.run(
                    &depth.final_output,
                    &depth.targets,
                    &mut depth_loss,
                    pass.scale * factors[mtp_losses.len()] / depth.predicted as f32,
                    0.0,
                )?);
                mtp_losses.push(depth_loss);
            }
        }
        (grad_final, grad_depths)
    };

    let grad_trunk = match &pass {
        Some(pass) => mtp_backward(model, &gpu, &cache, pass, &grad_depths)?,
        None => None,
    };
    // After the backward pass, not before: this download drains the stream,
    // and the backward pass does not need the value.
    let _timer = crate::gpu_transformer::fp8_profile::section(&context.stream, "backward");
    let stack_loss = cache.stack.auxiliary_loss;
    let memory = cache.memory.take();
    let grad_memory = backward_from_final(
        model,
        context,
        cache,
        memory.as_ref(),
        &grad_final,
        grad_trunk.as_ref(),
        prefetch,
    )?;
    let loss = gpu.download(&loss)?;
    let lm_loss = loss[0] / predicted as f32;
    let mut auxiliary_loss = stack_loss + loss[1] / predicted as f32;
    let mut mtp_loss = 0.0;
    if let Some(pass) = &pass {
        let mut total = 0.0;
        for ((depth, sums), factor) in pass.depths.iter().zip(&mtp_losses).zip(factors) {
            total += gpu.download(sums)?[0] / depth.predicted as f32 * factor;
        }
        mtp_loss = total / pass.depth as f32;
        auxiliary_loss += pass.weight * mtp_loss;
    }
    Ok((lm_loss, auxiliary_loss, mtp_loss, grad_memory))
}

/// The LM head and its loss over one set of rows, chunk by chunk: the trunk's
/// final hidden state, then each MTP depth's, through the same head.
struct HeadPass<'a, 'g> {
    gpu: &'a Gpu<'g>,
    head: &'a mut DeviceParam,
    reduced: &'a mut Option<HeadBf16>,
    rows: usize,
    chunk: usize,
}

impl HeadPass<'_, '_> {
    /// Accumulates the head's gradient and `[cross-entropy, z-loss]` sums
    /// into `loss`, and returns `dL/dinput` with every row scaled by
    /// `inverse_predicted`.
    fn run(
        &mut self,
        input: &Act,
        targets: &CudaSlice<i32>,
        loss: &mut CudaSlice<f32>,
        inverse_predicted: f32,
        z_loss: f32,
    ) -> Result<CudaSlice<f32>, NetworkError> {
        let gpu = self.gpu;
        let (rows, vocab, d_model) = (self.rows, self.head.rows(), self.head.cols());
        let mut grad = gpu.zeros(rows * d_model)?;
        let input = input.wide();
        let mut start = 0;
        while start < rows {
            let count = self.chunk.min(rows - start);
            let input = input.slice(start * d_model..(start + count) * d_model);
            let targets = targets.slice(start..start + count);
            let mut out = grad.slice_mut(start * d_model..(start + count) * d_model);
            if let Some(reduced) = self.reduced.as_mut() {
                reduced.chunk(
                    gpu,
                    self.head,
                    &input,
                    &targets,
                    &mut *loss,
                    &mut out,
                    count,
                    inverse_predicted,
                    z_loss,
                )?;
                start += count;
                continue;
            }
            let mut logits = gpu.linear(self.head, &input, count)?;
            unsafe {
                gpu.context
                    .stream
                    .launch_builder(&gpu.context.model.cross_entropy)
                    .arg(&mut logits)
                    .arg(&mut *loss)
                    .arg(&targets)
                    .arg(&(count as i32))
                    .arg(&(vocab as i32))
                    .arg(&inverse_predicted)
                    .arg(&z_loss)
                    .launch(row_per_block(count))
                    .map_err(cuda_err("cross-entropy kernel"))?;
            }
            // `logits` now holds dL/dlogits for this chunk.
            gpu.linear_backward_input(self.head, &logits, &mut out, count, 0.0)?;
            gpu.accumulate_weight_grad(self.head, &logits, &input, count)?;
            start += count;
        }
        Ok(grad)
    }
}

/// What the MTP head's backward needs from its forward, every depth's.
struct MtpPass {
    depths: Vec<MtpDepth>,
    hidden_weight: CudaSlice<f32>,
    embedding_weight: CudaSlice<f32>,
    /// `lambda / D`, the factor on every depth's `dL/dlogits`.
    scale: f32,
    weight: f32,
    depth: usize,
}

struct MtpDepth {
    ids: CudaSlice<u32>,
    targets: CudaSlice<i32>,
    predicted: usize,
    hidden_normed: Act,
    hidden_inverse_rms: CudaSlice<f32>,
    embedded: CudaSlice<f32>,
    embedded_normed: Act,
    embedded_inverse_rms: CudaSlice<f32>,
    stack: GpuStack,
    /// `h^k`, the block's output and the next depth's input.
    output: CudaSlice<f32>,
    final_inverse_rms: CudaSlice<f32>,
    final_output: Act,
}

/// The device twin of `TransformerLm::mtp_forward`, up to the logits: every
/// depth's `final_norm(h^k)`, which the shared head then scores. `None`
/// without a head.
fn mtp_forward(
    model: &TransformerLm,
    gpu: &Gpu<'_>,
    batch: &TokenBatch,
    trunk: &GpuCache,
) -> Result<Option<MtpPass>, NetworkError> {
    let (Some(head), Some(config)) = (&model.mtp, &model.config.mtp) else {
        return Ok(None);
    };
    let (rows, seq_len, sequences) = (batch.rows(), batch.seq_len(), batch.batch());
    let d_model = model.config.d_model;
    let embedding = model.embedding.weight.device.as_ref().ok_or_else(|| {
        NetworkError::Cuda("the embedding table is not resident on the device".into())
    })?;
    let projection = device_of(&head.projection)?;
    let hidden_weight = gpu.upload(&head.hidden_norm.weight.value.data)?;
    let embedding_weight = gpu.upload(&head.embedding_norm.weight.value.data)?;
    let layout = batch.layout();
    let flags: Vec<i32> = (0..rows)
        .map(|row| i32::from(layout.is_valid(row)))
        .collect();
    let valid_tokens = flags.iter().filter(|&&flag| flag != 0).count();

    let mut depths: Vec<MtpDepth> = Vec::new();
    for depth in 1..=config.depth {
        let targets = crate::mtp::targets(batch, depth);
        let predicted = targets.iter().flatten().count();
        // Each depth's targets are a subset of the one before it.
        if predicted == 0 {
            break;
        }
        let targets: Vec<i32> = targets
            .iter()
            .map(|target| target.map_or(-1, |id| id as i32))
            .collect();
        let ids = gpu.upload_indices(&crate::mtp::inputs(batch, depth))?;
        let mut embedded = gpu.uninit(rows * d_model)?;
        gpu.gather(
            &mut embedded.slice_mut(..),
            &embedding.value().slice(..),
            &ids,
            rows,
            d_model,
        )?;
        let hidden = depths
            .last()
            .map_or(&trunk.final_input, |last| &last.output);
        let (hidden_normed, hidden_inverse_rms, _) = gpu.rmsnorm(
            hidden,
            &hidden_weight.as_view(),
            rows,
            d_model,
            head.hidden_norm.eps,
            false,
            false,
        )?;
        let (embedded_normed, embedded_inverse_rms, _) = gpu.rmsnorm(
            &embedded,
            &embedding_weight.as_view(),
            rows,
            d_model,
            head.embedding_norm.eps,
            false,
            false,
        )?;
        // `W_p [a; b]` as `W_p[:, :d] a + W_p[:, d:] b`, which needs no
        // joined copy of the two halves.
        let mut projected = gpu.uninit(rows * d_model)?;
        for (offset, beta, half) in [(0, 0.0, &hidden_normed), (d_model, 1.0, &embedded_normed)] {
            gemm_rhs_transposed(
                gpu.context,
                &half.wide(),
                d_model,
                &projection.value().slice(offset..),
                2 * d_model,
                &mut projected,
                d_model,
                rows,
                d_model,
                d_model,
                1.0,
                beta,
            )?;
        }
        let (output, stack) = forward_stack(
            gpu,
            std::slice::from_ref(&head.block),
            vec![0],
            vec![0],
            &[],
            projected,
            gpu.upload_flags(&flags)?,
            valid_tokens,
            rows,
            seq_len,
            sequences,
            None,
        )?;
        let (final_output, final_inverse_rms, _) = gpu.rmsnorm(
            &output,
            &trunk.final_weight.as_view(),
            rows,
            d_model,
            model.final_norm.eps,
            false,
            false,
        )?;
        depths.push(MtpDepth {
            ids,
            targets: gpu.upload_signed(&targets)?,
            predicted,
            hidden_normed,
            hidden_inverse_rms,
            embedded,
            embedded_normed,
            embedded_inverse_rms,
            stack,
            output,
            final_inverse_rms,
            final_output,
        });
    }
    Ok(Some(MtpPass {
        depths,
        hidden_weight,
        embedding_weight,
        scale: config.loss_weight / config.depth as f32,
        weight: config.loss_weight,
        depth: config.depth,
    }))
}

/// The device twin of `TransformerLm::mtp_backward`: every depth, last first,
/// from the `dL/d final_norm(h^k)` the head handed back. Returns the gradient
/// on the trunk's last block output, `None` if no depth ran.
fn mtp_backward(
    model: &mut TransformerLm,
    gpu: &Gpu<'_>,
    trunk: &GpuCache,
    pass: &MtpPass,
    grads: &[CudaSlice<f32>],
) -> Result<Option<CudaSlice<f32>>, NetworkError> {
    let rows = trunk.stack.rows;
    let d_model = model.config.d_model;
    let head = model.mtp.as_mut().expect("a pass implies a head");
    // Keep the hidden and embedding gradients after the shared block norms.
    let end = norm_size(std::slice::from_ref(&head.block), d_model);
    let mut grad_norms = gpu.zeros(end + 2 * d_model)?;
    let hidden_slot = end..end + d_model;
    let embedding_slot = end + d_model..end + 2 * d_model;
    let mut carry: Option<CudaSlice<f32>> = None;
    for (index, depth) in pass.depths.iter().enumerate().rev() {
        let grad = &grads[index];
        let blocks = std::slice::from_mut(&mut head.block);
        let (grad_output, grad_output_act) = gpu.rmsnorm_backward(
            &depth.output,
            grad,
            &trunk.final_weight,
            &depth.final_inverse_rms,
            &mut grad_norms.slice_mut(0..d_model),
            carry.as_ref().unwrap_or(grad),
            carry.is_some(),
            stack_operand(gpu, blocks, Some(0)),
            rows,
            d_model,
        )?;
        let grad_projected = backward_stack(
            gpu,
            blocks,
            &depth.stack,
            grad_output,
            grad_output_act,
            &mut grad_norms,
            None,
        )?;

        let projection = device_of_mut(&mut head.projection)?;
        let mut grad_halves = Vec::with_capacity(2);
        for (offset, normed) in [(0, &depth.hidden_normed), (d_model, &depth.embedded_normed)] {
            let mut grad_half = gpu.uninit(rows * d_model)?;
            gemm_plain(
                gpu.context,
                &grad_projected,
                d_model,
                &projection.value().slice(offset..),
                2 * d_model,
                &mut grad_half,
                d_model,
                rows,
                d_model,
                d_model,
                1.0,
                0.0,
            )?;
            grad_halves.push(grad_half);
            if projection.is_frozen() {
                continue;
            }
            // Each half writes its own columns, so the buffer is zeroed once
            // and both accumulate onto it.
            projection.clear_grad()?;
            gemm_lhs_transposed(
                gpu.context,
                &grad_projected,
                d_model,
                &normed.wide(),
                d_model,
                &mut projection.negated_grad_mut().slice_mut(offset..),
                2 * d_model,
                rows,
                d_model,
                d_model,
                -1.0,
                1.0,
            )?;
        }
        let hidden = match index {
            0 => &trunk.final_input,
            _ => &pass.depths[index - 1].output,
        };
        let (grad_hidden, _) = gpu.rmsnorm_backward(
            hidden,
            &grad_halves[0],
            &pass.hidden_weight,
            &depth.hidden_inverse_rms,
            &mut grad_norms.slice_mut(hidden_slot.clone()),
            &grad_halves[0],
            false,
            None,
            rows,
            d_model,
        )?;
        let (grad_embedded, _) = gpu.rmsnorm_backward(
            &depth.embedded,
            &grad_halves[1],
            &pass.embedding_weight,
            &depth.embedded_inverse_rms,
            &mut grad_norms.slice_mut(embedding_slot.clone()),
            &grad_halves[1],
            false,
            None,
            rows,
            d_model,
        )?;
        let embedding = model.embedding.weight.device.as_mut().ok_or_else(|| {
            NetworkError::Cuda("the embedding table is not resident on the device".into())
        })?;
        if !embedding.is_frozen() {
            // Zeroes only if nothing wrote this step's gradient yet; the
            // trunk's own scatter then adds on top.
            embedding.clear_grad()?;
            gpu.scatter_negated(
                embedding.negated_grad_mut(),
                &grad_embedded,
                &depth.ids,
                rows,
                d_model,
            )?;
        }
        carry = Some(grad_hidden);
    }

    let values = gpu.download(&grad_norms)?;
    Gpu::accumulate_host_grad(&mut model.final_norm.weight, &values[0..d_model]);
    accumulate_block_norms(std::slice::from_mut(&mut head.block), &values, d_model);
    Gpu::accumulate_host_grad(&mut head.hidden_norm.weight, &values[hidden_slot]);
    Gpu::accumulate_host_grad(&mut head.embedding_norm.weight, &values[embedding_slot]);
    Ok(carry)
}

/// The LM head run in BF16, behind [`crate::TransformerBuilder::mixed_precision`].
///
/// The head is the one part of the step where reduced precision is worth its
/// casts: its three GEMMs are about three quarters of all GEMM time, because
/// every one of them is `vocab`-wide. Weights, optimizer state and the
/// gradient that leaves for the rest of the network all stay FP32; only the
/// head's own multiplier inputs, its logits and its two gradient products are
/// BF16, and cuBLAS still accumulates those in FP32.
///
/// No loss scaling. BF16 has FP32's exponent range, so the smallest gradient
/// here, around `1 / predicted_tokens`, is some thirty orders of magnitude
/// above the smallest normal BF16 and nothing underflows that FP32 would have
/// kept.
struct HeadBf16 {
    /// The head weight, cast once per step.
    weight: CudaSlice<bf16>,
    /// One chunk's product `-dL/dW`, widened into the FP32 gradient after
    /// every chunk rather than accumulated in BF16.
    weight_grad: CudaSlice<bf16>,
    input: CudaSlice<bf16>,
    logits: CudaSlice<bf16>,
    grad_input: CudaSlice<bf16>,
}

impl HeadBf16 {
    fn new(gpu: &Gpu, head: &DeviceParam, chunk: usize) -> Result<Self, NetworkError> {
        let (vocab, d_model) = (head.rows(), head.cols());
        let mut weight = gpu.uninit_bf16(vocab * d_model)?;
        gpu.cast_to_bf16(&mut weight, &head.value().slice(..), vocab * d_model)?;
        Ok(Self {
            weight,
            // A frozen head takes no gradient, so the buffer that would carry
            // one is a placeholder.
            weight_grad: gpu.uninit_bf16(if head.is_frozen() { 1 } else { vocab * d_model })?,
            input: gpu.uninit_bf16(chunk * d_model)?,
            logits: gpu.uninit_bf16(chunk * vocab)?,
            grad_input: gpu.uninit_bf16(chunk * d_model)?,
        })
    }

    /// Forward, loss and both gradients for one chunk of rows.
    ///
    /// `grad_input` is overwritten, and `head`'s negated gradient accumulated
    /// into, exactly as the FP32 path does.
    #[allow(clippy::too_many_arguments)]
    fn chunk(
        &mut self,
        gpu: &Gpu,
        head: &mut DeviceParam,
        input: &CudaView<'_, f32>,
        targets: &CudaView<'_, i32>,
        loss: &mut CudaSlice<f32>,
        grad_input: &mut CudaViewMut<'_, f32>,
        count: usize,
        inverse_predicted: f32,
        z_loss: f32,
    ) -> Result<(), NetworkError> {
        let (vocab, d_model) = (head.rows(), head.cols());
        gpu.cast_to_bf16(&mut self.input, input, count * d_model)?;
        gemm_rhs_transposed(
            gpu.context,
            &self.input,
            d_model,
            &self.weight,
            d_model,
            &mut self.logits,
            vocab,
            count,
            vocab,
            d_model,
            bf16::ONE,
            bf16::ZERO,
        )?;
        unsafe {
            gpu.context
                .stream
                .launch_builder(&gpu.context.model.cross_entropy_bf16)
                .arg(&mut self.logits)
                .arg(loss)
                .arg(targets)
                .arg(&(count as i32))
                .arg(&(vocab as i32))
                .arg(&inverse_predicted)
                .arg(&z_loss)
                .launch(row_per_block(count))
                .map_err(cuda_err("cross-entropy kernel"))?;
        }
        // `self.logits` now holds dL/dlogits for this chunk.
        gemm_plain(
            gpu.context,
            &self.logits,
            vocab,
            &self.weight,
            d_model,
            &mut self.grad_input,
            d_model,
            count,
            d_model,
            vocab,
            bf16::ONE,
            bf16::ZERO,
        )?;
        gpu.cast_from_bf16(grad_input, &self.grad_input, count * d_model)?;
        if head.is_frozen() {
            return Ok(());
        }
        gemm_lhs_transposed(
            gpu.context,
            &self.logits,
            vocab,
            &self.input,
            d_model,
            &mut self.weight_grad,
            d_model,
            count,
            vocab,
            d_model,
            bf16::NEG_ONE,
            bf16::ZERO,
        )?;
        head.clear_grad()?;
        gpu.accumulate_bf16(head.negated_grad_mut(), &self.weight_grad, vocab * d_model)
    }
}

/// Next-token target per row, or -1 where a row predicts nothing.
///
/// Padding rows and the last position of every sequence predict nothing, which
/// is the same rule [`crate::causal_lm_loss_batch`] applies on the host.
fn causal_targets(batch: &TokenBatch, vocab: usize) -> Result<Vec<i32>, NetworkError> {
    let ids = batch.ids();
    let mut targets = vec![-1i32; batch.rows()];
    for row in 0..batch.rows() {
        // -1 is what the kernel reads as "this row predicts nothing", so a
        // masked position needs no separate machinery on the device: it is
        // spelled the same way as padding.
        if !batch.predicts(row) {
            continue;
        }
        let id = ids[row + 1];
        if id as usize >= vocab {
            return Err(NetworkError::TokenOutOfRange {
                id,
                vocab_size: vocab,
            });
        }
        let tag = batch.pair_tags.get(row).copied().unwrap_or(0);
        if tag != 0 {
            // A sequence pair must fit in one head chunk in both precisions.
            assert!(
                matches!(vocab, 8192 | 16384)
                    && batch.rows() <= head_chunk_rows(batch.rows(), vocab, 4)
            );
        }
        targets[row] = id as i32 + tag * vocab as i32;
    }
    Ok(targets)
}

/// How many rows of logits to hold at once.
///
/// Small enough that the chunk fits comfortably alongside the activations,
/// large enough that the head's GEMMs still have a tall `M`. A 32k vocabulary
/// gives about 2000 rows, which cuBLAS is already happy with.
fn head_chunk_rows(rows: usize, vocab: usize, logit_bytes: usize) -> usize {
    #[cfg(test)]
    {
        let forced = CHUNK_ROWS_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
        if forced > 0 {
            return forced.min(rows.max(1));
        }
    }
    // NOTE: one fixed budget, not a tuned schedule. Make it a builder knob
    // if a model ever wants a different trade against activation memory.
    const BUDGET_BYTES: usize = 256 << 20;
    (BUDGET_BYTES / (vocab * logit_bytes)).clamp(1, rows.max(1))
}

/// The device half of a [`Decoder`](crate::transformer::Decoder): every
/// layer's projected rows for the positions decoded so far.
///
/// Under mixed precision, when every layer's attention fits the fused decode
/// and flash kernels, a layer keeps `[key, value]` rows in BF16 (`narrow`),
/// and each call projects its queries into scratch. Otherwise it keeps whole
/// FP32 `[query, key, value]` rows, so the projection GEMM writes straight
/// into the cache and the cuBLAS path reads it in place.
///
/// With several sequences the rows interleave position-major, row
/// `position * sequences + sequence`, so one decode step's new rows are
/// contiguous and the projection still writes them in place.
pub(crate) struct DeviceKv {
    /// A narrow cache's rows are BF16 pairs in `f32` slots. Empty for a
    /// layer that is not attention.
    layers: Vec<CudaSlice<f32>>,
    /// A Gated DeltaNet layer's recurrent state, `None` for attention.
    recurrent: Vec<Option<crate::gpu_gated_delta::DecodeState>>,
    /// Each layer's row width in `f32` slots: `(heads + 2 * kv_heads) *
    /// head_dim`, or `kv_heads * head_dim` (keys and values in BF16) when
    /// `narrow`.
    widths: Vec<usize>,
    narrow: bool,
    /// Whether an MLA layer keeps `[C | k_r]` in BF16, two to an `f32` slot:
    /// under mixed precision, when every MLA layer's `kv_rank` is even.
    narrow_latent: bool,
    length: usize,
    /// Positions the row flags hold room for; they grow on demand, doubling,
    /// up to `max_seq_len`.
    capacity: usize,
    /// Per layer, the first position its buffer holds: past zero only for a
    /// window layer, which drops positions no later query can see.
    bases: Vec<usize>,
    /// Per layer, the positions its buffer holds room for from `bases` on.
    caps: Vec<usize>,
    /// Per layer, its attention window, zero for none.
    windows: Vec<usize>,
    /// Positions a window layer keeps past its window, so that a cut of up to
    /// that many, such as a rejected speculative draft, stays in the cache.
    slack: usize,
    sequences: usize,
    /// One flag per cached row, zero where the row is padding a shorter
    /// sequence of a batch out to the longest. Attention skips those keys.
    slots: CudaSlice<i32>,
    /// Whether any slot so far is padding; until then the prompt path skips
    /// its mask kernel.
    padded: bool,
    /// Per layer, row flags of its own in place of `slots`: a looped
    /// attention layer under depth routing, zero where a token skipped the
    /// pass.
    routed: Vec<Option<CudaSlice<i32>>>,
    /// Each sequence's padding positions, all at its start, set by the first
    /// feed, the only one that may be uneven.
    lead: Vec<usize>,
    /// Every weight pack the decode has asked for. The model is borrowed for
    /// the decoder's life, so a pack never goes stale, and repacking on every
    /// token was half of a decode step's kernel time.
    packs: PackMemo,
    /// The LM head narrowed to BF16 under mixed precision, or int8 in int8
    /// mode, made on first use. The FP32 head was a fifth of a decode step's
    /// kernel time. Shared with forks.
    head: Option<Arc<Act>>,
    /// Set from [`TransformerLm::set_int8_decode`] when the decoder is made:
    /// every projection and the head run as int8 weights.
    int8: bool,
    /// `Some` asks every [`decode`] to leave the trunk output of all its rows
    /// here, before the final norm: what an MTP head drafts from.
    pub(crate) hidden: Option<Matrix>,
}

/// Packed weights by first weight's address, part count and precision.
pub(crate) type PackMemo = std::collections::HashMap<(usize, usize, bool), Arc<Act>>;

impl DeviceKv {
    pub(crate) fn new(
        model: &TransformerLm,
        context: &Arc<GpuContext>,
        sequences: usize,
    ) -> Result<Self, NetworkError> {
        // One cache per pass: a looped block reads different rows each time.
        let passes: Vec<_> = model
            .config
            .schedule()
            .iter()
            .map(|&index| &model.blocks[index])
            .collect();
        let mut kv = Self::of_blocks(&passes, model.int8_decode, context, sequences)?;
        // Under depth routing a looped attention layer has an entry only for
        // the tokens that took its pass, so it keeps its own row flags.
        if let (Some(_), Some(looping)) = (&model.config.mor, model.config.looping) {
            let gpu = Gpu { context };
            for layer in looping.start..looping.start + looping.len * looping.count {
                if kv.widths[layer] > 0 {
                    kv.routed[layer] = Some(gpu.upload_flags(&[1])?);
                }
            }
        }
        Ok(kv)
    }

    /// [`new`](Self::new) for any stack of blocks, such as an MTP head's.
    pub(crate) fn of_blocks(
        blocks: &[&TransformerBlock],
        int8: bool,
        context: &Arc<GpuContext>,
        sequences: usize,
    ) -> Result<Self, NetworkError> {
        let gpu = Gpu { context };
        let narrow = context.mixed_precision
            && context.flash.is_some()
            && blocks.iter().all(|block| match &block.mixer {
                Mixer::Attention(attention) => {
                    crate::cuda_flash::eligible(true, attention.head_dim())
                        && attention.num_heads() / attention.num_kv_heads() <= DECODE_GROUP
                }
                // Other mixers keep their own caches, so a hybrid's window
                // layers still take BF16 keys and values.
                _ => true,
            });
        let narrow_latent = context.mixed_precision
            && blocks.iter().all(|block| match &block.mixer {
                Mixer::Mla(mla) => mla.config().kv_rank.is_multiple_of(2),
                _ => true,
            });
        let widths: Vec<usize> = blocks
            .iter()
            .map(|block| {
                if let Mixer::Mla(mla) = &block.mixer {
                    // The normed latent `C` and the rotated `k_r`, BF16 pairs
                    // when `narrow_latent`.
                    let width = mla.config().kv_rank + mla.config().rope_dim;
                    return if narrow_latent { width / 2 } else { width };
                }
                let Mixer::Attention(attention) = &block.mixer else {
                    return 0;
                };
                let kv_width = attention.num_kv_heads() * attention.head_dim();
                if narrow {
                    kv_width
                } else {
                    attention.num_heads() * attention.head_dim() + 2 * kv_width
                }
            })
            .collect();
        let windows = blocks
            .iter()
            .map(|block| match &block.mixer {
                Mixer::Attention(attention) => attention.window().unwrap_or(0),
                _ => 0,
            })
            .collect();
        let recurrent = blocks
            .iter()
            .map(|block| match &block.mixer {
                Mixer::GatedDelta(layer) => {
                    crate::gpu_gated_delta::DecodeState::new(&gpu, &layer.config, sequences)
                        .map(Some)
                }
                _ => Ok(None),
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            layers: widths
                .iter()
                .map(|_| gpu.uninit(0))
                .collect::<Result<_, _>>()?,
            recurrent,
            widths,
            narrow,
            narrow_latent,
            length: 0,
            capacity: 0,
            bases: vec![0; blocks.len()],
            caps: vec![0; blocks.len()],
            windows,
            slack: 0,
            sequences,
            slots: gpu.upload_flags(&[1])?,
            padded: false,
            routed: blocks.iter().map(|_| None).collect(),
            lead: vec![0; sequences],
            packs: PackMemo::new(),
            head: None,
            int8,
            hidden: None,
        })
    }

    /// Number of cached positions, the absolute position of the next token.
    pub(crate) fn len(&self) -> usize {
        self.length
    }

    /// Whether [`truncate`](Self::truncate) can keep any prefix: false
    /// once a layer is recurrent, as [`MixerState::can_truncate`] says.
    ///
    /// [`MixerState::can_truncate`]: crate::mixer::MixerState::can_truncate
    pub(crate) fn can_truncate(&self) -> bool {
        self.recurrent.iter().all(Option::is_none)
    }

    /// Copies of the recurrent layers' states, which [`restore`](Self::restore)
    /// puts back.
    pub(crate) fn snapshot(
        &self,
    ) -> Result<Vec<Option<crate::gpu_gated_delta::DecodeState>>, NetworkError> {
        self.recurrent
            .iter()
            .map(|state| state.as_ref().map(|state| state.fork()).transpose())
            .collect()
    }

    /// Back to `positions`, the length when `snapshot` was taken: the
    /// recurrent states are the snapshot's, every other layer truncates.
    pub(crate) fn restore(
        &mut self,
        snapshot: Vec<Option<crate::gpu_gated_delta::DecodeState>>,
        positions: usize,
    ) {
        assert!(
            positions <= self.length,
            "a snapshot is of an earlier length"
        );
        assert!(
            self.keeps(positions),
            "a window cache that dropped positions cannot go back to {positions}"
        );
        self.recurrent = snapshot;
        self.length = positions;
    }

    /// Whether every window layer still holds the positions a query at
    /// `positions` reads: true for a cut to zero or past the end.
    pub(crate) fn keeps(&self, positions: usize) -> bool {
        positions == 0
            || positions >= self.length
            || self
                .bases
                .iter()
                .zip(&self.windows)
                .all(|(&base, &window)| base == 0 || base + window - 1 <= positions)
    }

    /// Keeps `positions` more than each window needs, as
    /// [`KvCache::set_slack`](crate::attention::KvCache::set_slack) does.
    pub(crate) fn set_slack(&mut self, positions: usize) {
        self.slack = positions;
    }

    /// Forgets every position from `positions` on. A recurrent layer keeps
    /// all of them or none: any other cut panics, as the host state's does.
    /// The state is zeroed by the next [`decode`] that starts from 0.
    pub(crate) fn truncate(&mut self, positions: usize) {
        if positions < self.length && positions > 0 && !self.can_truncate() {
            panic!(
                "a Gated DeltaNet state of {} positions cannot be cut to {positions}; \
                 truncate to 0 and re-prefill",
                self.length
            );
        }
        assert!(
            self.keeps(positions),
            "a window cache that dropped positions cannot be cut to {positions}"
        );
        if positions == 0 {
            self.bases.fill(0);
        }
        self.length = self.length.min(positions);
    }

    /// Makes room for `positions` positions, at least doubling the capacity
    /// so a session grows its buffers a logarithmic number of times.
    ///
    /// A window layer that runs out of room first drops the positions before
    /// its window (and the slack), then takes twice what it keeps and the
    /// new rows, so its buffer stays a few windows long whatever the context.
    fn reserve(&mut self, gpu: &Gpu, positions: usize, limit: usize) -> Result<(), NetworkError> {
        let sequences = self.sequences;
        for layer in 0..self.layers.len() {
            let (width, base) = (self.widths[layer], self.bases[layer]);
            if width == 0 || positions - base <= self.caps[layer] {
                continue;
            }
            let (from, room) = match self.windows[layer] {
                0 => (base, (positions - base).max(2 * self.caps[layer])),
                window => {
                    let from = self
                        .length
                        .saturating_sub(window - 1 + self.slack)
                        .max(base);
                    (from, 2 * (positions - from))
                }
            };
            let room = room.min(limit - from);
            // Zeroed, not `uninit`: a slot a routed pass skips is never
            // written, and a masked read of it is still 0 * value, NaN on
            // stale bits.
            let mut grown = gpu.zeros(room * sequences * width)?;
            let (start, end) = (
                (from - base) * sequences * width,
                (self.length - base) * sequences * width,
            );
            if end > start {
                gpu.context
                    .stream
                    .memcpy_dtod(
                        &self.layers[layer].slice(start..end),
                        &mut grown.slice_mut(..end - start),
                    )
                    .map_err(cuda_err("KV cache copy"))?;
            }
            self.layers[layer] = grown;
            self.caps[layer] = room;
            self.bases[layer] = from;
        }
        if positions <= self.capacity {
            return Ok(());
        }
        let capacity = positions.max(2 * self.capacity).min(limit);
        let (kept, rows) = (self.length * self.sequences, capacity * self.sequences);
        for flags in std::iter::once(&mut self.slots).chain(self.routed.iter_mut().flatten()) {
            let mut grown = gpu.upload_flags(&vec![1; rows])?;
            if kept > 0 {
                gpu.context
                    .stream
                    .memcpy_dtod(&flags.slice(..kept), &mut grown.slice_mut(..kept))
                    .map_err(cuda_err("KV cache copy"))?;
            }
            *flags = grown;
        }
        self.capacity = capacity;
        Ok(())
    }

    /// A copy of the cached rows that shares the weight packs and the head.
    pub(crate) fn fork(&self) -> Result<Self, NetworkError> {
        let copy = |slice: &CudaSlice<f32>| slice.try_clone().map_err(cuda_err("KV cache copy"));
        Ok(Self {
            layers: self.layers.iter().map(copy).collect::<Result<_, _>>()?,
            recurrent: self
                .recurrent
                .iter()
                .map(|state| state.as_ref().map(|state| state.fork()).transpose())
                .collect::<Result<_, _>>()?,
            widths: self.widths.clone(),
            narrow: self.narrow,
            narrow_latent: self.narrow_latent,
            length: self.length,
            capacity: self.capacity,
            bases: self.bases.clone(),
            caps: self.caps.clone(),
            windows: self.windows.clone(),
            slack: self.slack,
            sequences: self.sequences,
            slots: self.slots.try_clone().map_err(cuda_err("KV cache copy"))?,
            padded: self.padded,
            routed: self
                .routed
                .iter()
                .map(|flags| {
                    flags
                        .as_ref()
                        .map(|flags| flags.try_clone().map_err(cuda_err("KV cache copy")))
                        .transpose()
                })
                .collect::<Result<_, _>>()?,
            lead: self.lead.clone(),
            packs: self.packs.clone(),
            head: self.head.clone(),
            int8: self.int8,
            hidden: None,
        })
    }
}

/// Runs `ids` through the model against `kv` and returns the logits of each
/// sequence's last `positions` positions, `[positions * sequences,
/// vocab_size]` position-major. A decoder samples from the last one only;
/// speculative verification scores every new one.
///
/// `ids` holds the same number of new positions for every sequence of `kv`,
/// position-major: `ids[position * sequences + sequence]`. `valid` flags each
/// of them, zero for padding: no later position attends to a padding one, and
/// since rotary positions are relative, a sequence padded on the left scores
/// as if it started where its real tokens do.
///
/// Everything between the embedding gather and the logits stays on the
/// device; the host cached path instead round-trips every projection.
///
/// A model with an n-gram memory takes `memory`, the rows of `ids`. Under
/// depth routing the host picks each token's passes from one read of the
/// hidden rows a pass, and `depths` counts the tokens per depth.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode(
    model: &TransformerLm,
    context: &Arc<GpuContext>,
    ids: &[u32],
    kv: &mut DeviceKv,
    positions: usize,
    valid: &[i32],
    memory: Option<&Matrix>,
    mut depths: Option<&mut [usize]>,
) -> Result<Matrix, NetworkError> {
    let gpu = Gpu { context };
    let rows = ids.len();
    if valid.len() != rows {
        return Err(NetworkError::InvalidConfig(format!(
            "{rows} ids came with {} padding flags",
            valid.len()
        )));
    }
    let sequences = kv.sequences;
    let d_model = model.config.d_model;
    let vocab = model.embedding.vocab_size();
    for &id in ids {
        if id as usize >= vocab {
            return Err(NetworkError::TokenOutOfRange {
                id,
                vocab_size: vocab,
            });
        }
    }
    model.check_memory(rows, memory)?;
    let routed = model.config.mor.is_some() || memory.is_some();
    let steps = rows / sequences;
    if routed && steps > 1 {
        // A routed or memory prompt runs one position at a time, so
        // a token that leaves a loop runs none of its later blocks and the
        // per-layer flags stay exact; batch the positions and compact the
        // active rows if prefill time shows up.
        let kept = positions.min(steps);
        let mut logits = Vec::with_capacity(kept * sequences * vocab);
        let mut hidden = kv.hidden.as_ref().map(|_| Vec::new());
        for step in 0..steps {
            let span = step * sequences..(step + 1) * sequences;
            let read = memory.map(|memory| {
                let cols = memory.cols;
                Matrix::from_vec(
                    sequences,
                    cols,
                    memory.data[span.start * cols..span.end * cols].to_vec(),
                )
            });
            let part = decode(
                model,
                context,
                &ids[span.clone()],
                kv,
                1,
                &valid[span],
                read.as_ref(),
                depths.as_deref_mut(),
            )?;
            if step + kept >= steps {
                logits.extend(part.data);
            }
            if let Some(hidden) = &mut hidden {
                hidden.extend(
                    kv.hidden
                        .replace(Matrix::new(0, 0))
                        .expect("asked for")
                        .data,
                );
            }
        }
        if let Some(hidden) = hidden {
            kv.hidden = Some(Matrix::from_vec(rows, d_model, hidden));
        }
        return Ok(Matrix::from_vec(kept * sequences, vocab, logits));
    }

    let embedding = model.embedding.weight.device.as_ref().ok_or_else(|| {
        NetworkError::Cuda("the embedding table is not resident on the device".into())
    })?;
    let device_ids = gpu.upload_indices(ids)?;
    let mut hidden = gpu.uninit(rows * d_model)?;
    gpu.gather(
        &mut hidden.slice_mut(..),
        &embedding.value().slice(..),
        &device_ids,
        rows,
        d_model,
    )?;

    kv.reserve(&gpu, kv.length + rows / sequences, model.config.max_seq_len)?;
    let first = kv.length * sequences;
    context
        .stream
        .memcpy_htod(valid, &mut kv.slots.slice_mut(first..first + rows))
        .map_err(cuda_alloc_err("host to device copy", size_of_val(valid)))?;
    kv.padded |= valid.contains(&0);
    if kv.length == 0 {
        for state in kv.recurrent.iter_mut().flatten() {
            state.reset(&gpu)?;
        }
        kv.lead = (0..sequences)
            .map(|seq| {
                (0..rows / sequences)
                    .take_while(|&p| valid[p * sequences + seq] == 0)
                    .count()
            })
            .collect();
    }
    let valid_host = valid;
    let valid = gpu.upload_flags(valid)?;
    let lend = |memo: &mut PackMemo, into_context: bool| -> Result<(), NetworkError> {
        let mut slot = context
            .packs
            .lock()
            .map_err(|_| NetworkError::Cuda("the pack memo lock was poisoned".into()))?;
        if into_context {
            *slot = Some(std::mem::take(memo));
        } else {
            *memo = slot.take().unwrap_or_default();
        }
        Ok(())
    };
    // NOTE: one memo slot per context, so two decoders of one model
    // running at once swap memos and repack; both packs are still correct,
    // since a borrowed model's weights cannot move. Key the slot by decoder if
    // concurrent sessions ever matter.
    lend(&mut kv.packs, true)?;
    context.int8_decode.store(kv.int8, Ordering::Relaxed);
    let blocks = (|| {
        if routed {
            let hidden =
                decode_routed_blocks(&gpu, model, hidden, kv, valid_host, &valid, memory, depths)?;
            let final_weight = gpu.decode_norm(&model.final_norm.weight.value.data)?;
            return Ok((hidden, final_weight));
        }
        let padding = kv.padded.then_some(&kv.slots);
        for ((((&index, pass), cache), state), &base) in model
            .config
            .schedule()
            .iter()
            .zip(model.config.schedule_passes())
            .zip(&mut kv.layers)
            .zip(&mut kv.recurrent)
            .zip(&kv.bases)
        {
            let block = &model.blocks[index];
            hidden = decode_block(
                &gpu,
                block,
                pass,
                hidden,
                cache,
                state.as_mut(),
                if matches!(block.mixer, Mixer::Mla(_)) {
                    kv.narrow_latent
                } else {
                    kv.narrow
                },
                kv.length,
                base,
                sequences,
                rows,
                &valid,
                &kv.slots,
                padding,
                &kv.lead,
            )?;
        }
        let final_weight = gpu.decode_norm(&model.final_norm.weight.value.data)?;
        Ok::<_, NetworkError>((hidden, final_weight))
    })();
    context.int8_decode.store(false, Ordering::Relaxed);
    lend(&mut kv.packs, false)?;
    let (hidden, final_weight) = blocks?;
    kv.length += rows / sequences;
    if kv.hidden.is_some() {
        kv.hidden = Some(gpu.matrix(&hidden, rows, d_model)?);
    }

    // Position-major, so every sequence's last rows sit in one block.
    let kept = (positions * sequences).min(rows);
    decode_logits(&gpu, model, kv, &hidden, &final_weight, rows, kept)
}

/// [`decode`]'s blocks for one position of each sequence of a model with
/// depth routing or an n-gram memory. The memory fuses on the host. Before
/// each loop pass the host reads the hidden rows and picks the tokens that
/// take it, as the host decoder does. A pass no token takes runs no block;
/// under `Hidden` a looped layer flags the skipped rows off in its own flags,
/// under `Visible` they are read-only: their mixers write from the pass input.
// BatchDecoder masks instead of skipping; compact the rows if batched serving is ever measured.
#[allow(clippy::too_many_arguments)]
fn decode_routed_blocks(
    gpu: &Gpu<'_>,
    model: &TransformerLm,
    mut hidden: CudaSlice<f32>,
    kv: &mut DeviceKv,
    valid_host: &[i32],
    valid: &CudaSlice<i32>,
    memory: Option<&Matrix>,
    depths: Option<&mut [usize]>,
) -> Result<CudaSlice<f32>, NetworkError> {
    let (rows, d_model) = (valid_host.len(), model.config.d_model);
    let (offset, sequences) = (kv.length, kv.sequences);
    let schedule = model.config.schedule();
    let passes = model.config.schedule_passes();
    let fuses = |index: usize| {
        model
            .config
            .ngram_memory
            .as_ref()
            .is_some_and(|config| config.fuse_before.contains(&index))
    };
    // `frozen`: rows whose input is the pass input at every block, which
    // they read only.
    let run = |kv: &mut DeviceKv,
               layer: usize,
               mut hidden: CudaSlice<f32>,
               valid: &CudaSlice<i32>,
               frozen: Option<&Frozen>|
     -> Result<CudaSlice<f32>, NetworkError> {
        let index = schedule[layer];
        if let Some(memory) = memory.filter(|_| fuses(index)) {
            let read = gpu.matrix(&hidden, rows, d_model)?;
            hidden = gpu.upload(&model.fuse(index, read, Some(memory)).0.data)?;
        }
        if let Some(frozen) = frozen {
            frozen.overwrite(gpu, &mut hidden, d_model)?;
        }
        let block = &model.blocks[index];
        let narrow = if matches!(block.mixer, Mixer::Mla(_)) {
            kv.narrow_latent
        } else {
            kv.narrow
        };
        let (slots, padding) = match &kv.routed[layer] {
            Some(flags) => (flags, Some(flags)),
            None => (&kv.slots, kv.padded.then_some(&kv.slots)),
        };
        decode_block(
            gpu,
            block,
            passes[layer],
            hidden,
            &mut kv.layers[layer],
            kv.recurrent[layer].as_mut(),
            narrow,
            offset,
            kv.bases[layer],
            sequences,
            rows,
            valid,
            slots,
            padding,
            &kv.lead,
        )
    };
    let Some(looping) = model.config.looping.filter(|_| model.config.mor.is_some()) else {
        for layer in 0..schedule.len() {
            hidden = run(kv, layer, hidden, valid, None)?;
        }
        return Ok(hidden);
    };
    let exited = model.config.mor.as_ref().expect("depth routing").exited;
    for layer in 0..looping.start {
        hidden = run(kv, layer, hidden, valid, None)?;
    }
    let mut host = gpu.matrix(&hidden, rows, d_model)?;
    let positions = vec![offset; rows];
    let mut candidates: Vec<bool> = valid_host.iter().map(|&flag| flag != 0).collect();
    let mut taken = vec![0; rows];
    for pass in 0..looping.count {
        let (active, gates, shift) = model.route_pass(pass, &host, &candidates, &positions)?;
        let read_only = crate::transformer::read_only_rows(
            exited,
            valid_host.iter().map(|&flag| flag != 0),
            &active,
        );
        // The looped layers see the active rows and the read-only ones.
        let flags: Vec<i32> = if read_only.is_empty() {
            active.iter().map(|&a| i32::from(a)).collect()
        } else {
            valid_host.to_vec()
        };
        let first = looping.start + pass * looping.len;
        let layers = first..first + looping.len;
        let at = offset * sequences;
        for flags_of in kv.routed[layers.clone()].iter_mut().flatten() {
            gpu.context
                .stream
                .memcpy_htod(&flags, &mut flags_of.slice_mut(at..at + rows))
                .map_err(cuda_alloc_err(
                    "host to device copy",
                    size_of_val(&flags[..]),
                ))?;
        }
        if active.contains(&true) {
            let active_valid = gpu.upload_flags(&flags)?;
            let mut output = gpu.upload(&host.data)?;
            // Read-only rows beside active ones run the whole block,
            // masked as the batched decoder masks; compact them if batched
            // serving is ever measured.
            let frozen = Frozen::new(gpu, &output, &read_only, d_model)?;
            for layer in layers {
                output = run(kv, layer, output, &active_valid, frozen.as_ref())?;
            }
            let output = gpu.matrix(&output, rows, d_model)?;
            if pass == 0 && model.config.direct_first() {
                host = output;
            } else {
                crate::transformer::gate_into(&mut host, &output, &active, &gates, shift);
            }
            for (count, _) in taken.iter_mut().zip(&active).filter(|(_, a)| **a) {
                *count += 1;
            }
        } else if !read_only.is_empty() {
            // Every row is read-only: each looped layer's mixer writes its
            // keys and values or state from the pass input, and nothing else
            // runs. Under `Visible` the flags are `valid`.
            let input = gpu.upload(&host.data)?;
            for layer in layers {
                decode_write(gpu, model, kv, layer, &input, valid, offset, rows)?;
            }
        }
        candidates = active;
    }
    if let Some(depths) = depths {
        for (&count, _) in taken.iter().zip(valid_host).filter(|(_, v)| **v != 0) {
            depths[count - 1] += 1;
        }
    }
    hidden = gpu.upload(&host.data)?;
    for layer in looping.start + looping.len * looping.count..schedule.len() {
        hidden = run(kv, layer, hidden, valid, None)?;
    }
    Ok(hidden)
}

#[cfg(test)]
thread_local! {
    /// Fills every [`Gpu::uninit`] buffer with NaN, so a test sees a read of
    /// memory nothing wrote.
    pub(crate) static POISON_UNINIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Device decode's layers: 1 a whole block, 1000 a mixer write alone.
    pub(crate) static DECODE_WORK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A looped layer's mixer writes for read-only rows in decoding: the
/// attention norm of `input`, then keys and values or the state update. No
/// query output, no feed forward, no n-gram fusion: the block's input is
/// the frozen pass input.
#[allow(clippy::too_many_arguments)]
fn decode_write(
    gpu: &Gpu<'_>,
    model: &TransformerLm,
    kv: &mut DeviceKv,
    layer: usize,
    input: &CudaSlice<f32>,
    valid: &CudaSlice<i32>,
    offset: usize,
    rows: usize,
) -> Result<(), NetworkError> {
    #[cfg(test)]
    DECODE_WORK.set(DECODE_WORK.get() + 1_000);
    let block = &model.blocks[model.config.schedule()[layer]];
    let weight = gpu.decode_norm(&block.attention_norm.weight.value.data)?;
    let (normed, _, residual) = gpu.rmsnorm(
        input,
        &weight.wide(),
        rows,
        block.d_model(),
        block.attention_norm.eps,
        gpu.context.mixed_precision,
        true,
    )?;
    let mut residual = residual.expect("a norm asked for a duplicate returns one");
    let narrow = if matches!(block.mixer, Mixer::Mla(_)) {
        kv.narrow_latent
    } else {
        kv.narrow
    };
    let (slots, padding) = match &kv.routed[layer] {
        Some(flags) => (flags, Some(flags)),
        None => (&kv.slots, kv.padded.then_some(&kv.slots)),
    };
    decode_mixer(
        gpu,
        block,
        &normed,
        &mut residual,
        &mut kv.layers[layer],
        kv.recurrent[layer].as_mut(),
        narrow,
        offset,
        kv.bases[layer],
        kv.sequences,
        rows,
        valid,
        slots,
        padding,
        &kv.lead,
        true,
    )
}

/// The logits of the last `kept` of `rows` rows of `hidden`, the output of the
/// last block, through the final norm and the LM head.
fn decode_logits(
    gpu: &Gpu<'_>,
    model: &TransformerLm,
    kv: &mut DeviceKv,
    hidden: &CudaSlice<f32>,
    final_weight: &Act,
    rows: usize,
    kept: usize,
) -> Result<Matrix, NetworkError> {
    let (d_model, vocab) = (model.config.d_model, model.embedding.vocab_size());
    let narrow = gpu.context.mixed_precision;
    let (final_output, _, _) = gpu.rmsnorm(
        hidden,
        &final_weight.wide(),
        rows,
        d_model,
        model.final_norm.eps,
        narrow,
        false,
    )?;
    if !narrow && !kv.int8 {
        let last = final_output.wide().slice((rows - kept) * d_model..);
        let logits = gpu.linear(head_of(model)?, &last, kept)?;
        return gpu.matrix(&logits, kept, vocab);
    }
    if kv.head.is_none() {
        let head = head_of(model)?.value().slice(..);
        kv.head = Some(Arc::new(if kv.int8 {
            gpu.quantized(&head, vocab, d_model)?
        } else {
            gpu.narrowed(&head, vocab * d_model, true)?
        }));
    }
    let head = kv.head.as_ref().expect("made above");
    let last = final_output
        .all()
        .slice((rows - kept) * d_model * Act::element(narrow)..);
    let mut logits = gpu.uninit(kept * vocab)?;
    gpu.project(
        head,
        vocab,
        d_model,
        &last,
        narrow,
        &mut logits.slice_mut(..),
        kept,
        0.0,
    )?;
    gpu.matrix(&logits, kept, vocab)
}

/// One depth of the MTP head for `rows` new positions against `kv`, a cache
/// of the head's block made by [`DeviceKv::of_blocks`]: `hidden` is
/// `h^{k-1}` of those positions and `ids` the tokens `k` ahead. Returns
/// `h^k` of every row and the logits of the last one, as the host's
/// `MtpHead::forward_cached`, final norm and LM head give.
pub(crate) fn decode_mtp(
    model: &TransformerLm,
    context: &Arc<GpuContext>,
    hidden: &[f32],
    ids: &[u32],
    kv: &mut DeviceKv,
) -> Result<(Matrix, Matrix), NetworkError> {
    let head = model
        .mtp
        .as_ref()
        .ok_or_else(|| NetworkError::InvalidConfig("the model has no MTP head".into()))?;
    let gpu = Gpu { context };
    let (rows, d_model) = (ids.len(), model.config.d_model);
    let vocab = model.embedding.vocab_size();
    if hidden.len() != rows * d_model {
        return Err(NetworkError::InvalidConfig(format!(
            "{rows} ids came with {} hidden values",
            hidden.len()
        )));
    }
    if let Some(&id) = ids.iter().find(|&&id| id as usize >= vocab) {
        return Err(NetworkError::TokenOutOfRange {
            id,
            vocab_size: vocab,
        });
    }
    let embedding = model.embedding.weight.device.as_ref().ok_or_else(|| {
        NetworkError::Cuda("the embedding table is not resident on the device".into())
    })?;
    let projection = device_of(&head.projection)?;
    let device_ids = gpu.upload_indices(ids)?;
    let mut embedded = gpu.uninit(rows * d_model)?;
    gpu.gather(
        &mut embedded.slice_mut(..),
        &embedding.value().slice(..),
        &device_ids,
        rows,
        d_model,
    )?;
    let hidden = gpu.upload(hidden)?;
    kv.reserve(&gpu, kv.length + rows, model.config.max_seq_len)?;
    let valid = gpu.upload_flags(&vec![1; rows])?;
    let lend = |memo: &mut PackMemo, into_context: bool| -> Result<(), NetworkError> {
        let mut slot = context
            .packs
            .lock()
            .map_err(|_| NetworkError::Cuda("the pack memo lock was poisoned".into()))?;
        if into_context {
            *slot = Some(std::mem::take(memo));
        } else {
            *memo = slot.take().unwrap_or_default();
        }
        Ok(())
    };
    lend(&mut kv.packs, true)?;
    context.int8_decode.store(kv.int8, Ordering::Relaxed);
    let output = (|| {
        let mut normed = Vec::with_capacity(2);
        for (input, norm) in [
            (&hidden, &head.hidden_norm),
            (&embedded, &head.embedding_norm),
        ] {
            let weight = gpu.decode_norm(&norm.weight.value.data)?;
            let (out, _, _) =
                gpu.rmsnorm(input, &weight.wide(), rows, d_model, norm.eps, false, false)?;
            normed.push(out);
        }
        // `W_p [a; b]` as `W_p[:, :d] a + W_p[:, d:] b`, as in training.
        let mut projected = gpu.uninit(rows * d_model)?;
        for (offset, beta, half) in [(0, 0.0, &normed[0]), (d_model, 1.0, &normed[1])] {
            gemm_rhs_transposed(
                gpu.context,
                &half.wide(),
                d_model,
                &projection.value().slice(offset..),
                2 * d_model,
                &mut projected,
                d_model,
                rows,
                d_model,
                d_model,
                1.0,
                beta,
            )?;
        }
        let output = decode_block(
            &gpu,
            &head.block,
            0,
            projected,
            &mut kv.layers[0],
            None,
            if matches!(head.block.mixer, Mixer::Mla(_)) {
                kv.narrow_latent
            } else {
                kv.narrow
            },
            kv.length,
            kv.bases[0],
            1,
            rows,
            &valid,
            &kv.slots,
            None,
            &kv.lead,
        )?;
        let final_weight = gpu.decode_norm(&model.final_norm.weight.value.data)?;
        Ok::<_, NetworkError>((output, final_weight))
    })();
    context.int8_decode.store(false, Ordering::Relaxed);
    lend(&mut kv.packs, false)?;
    let (output, final_weight) = output?;
    kv.length += rows;
    let logits = decode_logits(&gpu, model, kv, &output, &final_weight, rows, 1)?;
    Ok((gpu.matrix(&output, rows, d_model)?, logits))
}

/// Positions per block of the fused decode attention, `DECODE_CHUNK` in the
/// kernel source.
const DECODE_CHUNK: usize = 64;

/// Most query heads one fused decode attention block serves per key-value
/// head, `DECODE_GROUP` in the kernel source.
const DECODE_GROUP: usize = 8;

/// [`forward_block`] for `rows` new rows, interleaved over `sequences`, after
/// `offset` cached positions, without anything kept for a backward pass.
#[allow(clippy::too_many_arguments)]
fn decode_block(
    gpu: &Gpu<'_>,
    block: &TransformerBlock,
    pass: usize,
    input: CudaSlice<f32>,
    cache: &mut CudaSlice<f32>,
    recurrent: Option<&mut crate::gpu_gated_delta::DecodeState>,
    narrow_cache: bool,
    offset: usize,
    base: usize,
    sequences: usize,
    rows: usize,
    valid: &CudaSlice<i32>,
    slots: &CudaSlice<i32>,
    padding: Option<&CudaSlice<i32>>,
    lead: &[usize],
) -> Result<CudaSlice<f32>, NetworkError> {
    #[cfg(test)]
    DECODE_WORK.set(DECODE_WORK.get() + 1);
    let d_model = block.d_model();
    let narrow = gpu.context.mixed_precision;

    let attention_weight = gpu.decode_norm(&block.attention_norm.weight.value.data)?;
    let (normed, _, residual) = gpu.rmsnorm(
        &input,
        &attention_weight.wide(),
        rows,
        d_model,
        block.attention_norm.eps,
        narrow,
        true,
    )?;
    let mut residual = residual.expect("a norm asked for a duplicate returns one");

    decode_mixer(
        gpu,
        block,
        &normed,
        &mut residual,
        cache,
        recurrent,
        narrow_cache,
        offset,
        base,
        sequences,
        rows,
        valid,
        slots,
        padding,
        lead,
        false,
    )?;
    let residual_scale = block.residual_scale;

    let feed_forward_weight = gpu.decode_norm(&block.feed_forward_norm.weight.value.data)?;
    let (normed, _, output) = gpu.rmsnorm(
        &residual,
        &feed_forward_weight.wide(),
        rows,
        d_model,
        block.feed_forward_norm.eps,
        narrow,
        true,
    )?;
    let mut output = output.expect("a norm asked for a duplicate returns one");
    let mut branch = gpu.branch(residual_scale, rows * d_model)?;
    let target = branch.as_mut().unwrap_or(&mut output);
    match &block.feed_forward {
        FeedForward::SwiGlu(ffn) => {
            forward_swiglu(gpu, ffn, &normed, target, rows)?;
        }
        FeedForward::Gelu(_) => return Err(unsupported("a GELU MLP")),
        FeedForward::Moe(moe)
            if rows <= ROUTED_GEMV_ROWS
                && (!gpu.context.int8_decode.load(Ordering::Relaxed)
                    || (moe.d_model() % 16 == 0 && moe.config.d_ff % 16 == 0)) =>
        {
            decode_moe(gpu, moe, &normed, target, valid, rows, pass)?;
        }
        FeedForward::Moe(moe) => {
            forward_moe(gpu, moe, &normed, target, valid, rows, rows, pass)?;
        }
    }
    gpu.join(&mut output, branch, residual_scale, rows * d_model)?;
    Ok(output)
}

#[cfg(test)]
thread_local! {
    /// The most keys the FP32 several-row attention path scored.
    pub(crate) static SCORED_HISTORY: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
thread_local! {
    /// Has `mla_decode` absorb the query once a chunk, as 6.0 did, so a test
    /// can hold the absorbed-once form against it.
    pub(crate) static MLA_ABSORB_PER_CHUNK: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Forces a chunk size so a test can drive the loop over several chunks.
///
/// A real vocabulary needs thousands of rows before the budget splits the
/// head, which no parity-sized model reaches. Results must not depend on the
/// chunk size, so a test that leaves this set only slows its neighbours down.
#[cfg(test)]
pub(crate) static CHUNK_ROWS_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// One block per row, sized for `ce_loss_grad`'s shared-memory reduction.
fn row_per_block(rows: usize) -> cudarc::driver::LaunchConfig {
    cudarc::driver::LaunchConfig {
        grid_dim: (rows.max(1) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Blocks per launch for the kernels that grid-stride over rows.
///
/// A row count in the hundreds of thousands does not need a block each: the
/// cap keeps enough blocks to fill the device several times over while
/// cutting the number of blocks that contend for a shared gradient column.
const ROW_GRID_BLOCKS: usize = 2048;

/// One warp per row, eight rows per block, every row its own warp.
fn warp_each(rows: usize) -> cudarc::driver::LaunchConfig {
    cudarc::driver::LaunchConfig {
        grid_dim: (rows.div_ceil(8).max(1) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Rows up to which [`Gpu::project`] runs an int8 weight as a GEMV. A batch
/// decode step is one row per sequence.
const Q8_GEMV_ROWS: usize = 16;

/// Up to this many rows, a decode step runs its routed experts as GEMVs that
/// read the routing on the device ([`decode_moe`]) rather than downloading it
/// to group the rows for cuBLAS.
const ROUTED_GEMV_ROWS: usize = 16;

/// Rows from which an int8 GEMV runs on the tensor cores (Ampere and later,
/// BF16 input, a width that is a multiple of 32). Default model: 4 sequences
/// 3075 to 3240 tokens/s, 16 sequences 5900 to 7600; one or two are even.
const Q8_MMA_ROWS: usize = 3;

/// One warp per row, eight rows per block.
fn warp_per_row_grid(rows: usize) -> cudarc::driver::LaunchConfig {
    cudarc::driver::LaunchConfig {
        grid_dim: (rows.div_ceil(8).clamp(1, ROW_GRID_BLOCKS) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn row_grid(rows: usize) -> cudarc::driver::LaunchConfig {
    cudarc::driver::LaunchConfig {
        grid_dim: (rows.clamp(1, ROW_GRID_BLOCKS) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Shared memory for `rmsnorm_bwd`'s per-block scale-gradient accumulator, or
/// `None` for a width that will not fit in the 48 KiB a block gets by default.
fn rmsnorm_smem(cols: usize) -> Option<u32> {
    let bytes = cols.checked_mul(4)?;
    (bytes <= 48 << 10).then_some(bytes as u32)
}

/// The rest of the backward pass, once the gradient with respect to the final
/// normalization's output is known.
///
/// [`backward`] gets there from a host `dL/dlogits`; [`train_step`] gets there
/// from the fused loss, one chunk of rows at a time.
fn backward_from_final(
    model: &mut TransformerLm,
    context: &Arc<GpuContext>,
    saved: impl std::borrow::Borrow<GpuCache>,
    memory: Option<&DeviceMemory>,
    grad_final: &CudaSlice<f32>,
    grad_trunk: Option<&CudaSlice<f32>>,
    mut prefetch: Option<&mut crate::multi_gpu::pipeline::Window<'_>>,
) -> Result<Matrix, NetworkError> {
    let gpu = Gpu { context };
    let cache = saved.borrow();
    let rows = cache.stack.rows;
    let d_model = model.config.d_model;

    // Every RMSNorm scale gradient in the model, in one buffer: slot 0 is the
    // final norm, then two slots per block. See [`Gpu::accumulate_host_grad`]
    // for why they are not downloaded where they are produced.
    let mut grad_norms = gpu.zeros(norm_size(&model.blocks, d_model))?;
    let (grad_hidden, grad_hidden_act) = gpu.rmsnorm_backward(
        &cache.final_input,
        grad_final,
        &cache.final_weight,
        &cache.final_inverse_rms,
        &mut grad_norms.slice_mut(0..d_model),
        // The MTP head's gradient on the same hidden state rides in as the
        // residual the kernel adds.
        grad_trunk.unwrap_or(grad_final),
        grad_trunk.is_some(),
        stack_operand(&gpu, &model.blocks, cache.stack.schedule.last().copied()),
        rows,
        d_model,
    )?;
    let width = model
        .config
        .ngram_memory
        .as_ref()
        .map_or(0, crate::NgramMemoryConfig::token_width);
    let mut grad_memory = memory
        .map(|memory| MemoryGrads::new(&gpu, memory))
        .transpose()?;
    let mut grad_hidden = backward_stack(
        &gpu,
        &mut model.blocks,
        &cache.stack,
        grad_hidden,
        grad_hidden_act,
        &mut grad_norms,
        grad_memory.as_mut(),
    )?;
    if let Some(routed) = &cache.routed {
        if let Some(pipeline) = prefetch.as_deref_mut() {
            // Only stage blocks whose final contribution has been enqueued.
            // Neither tied embeddings nor host norm gradients are ready here.
            let mut ready = vec![false; model.blocks.len()];
            for &i in &cache.stack.schedule {
                ready[i] = true;
            }
            for stack in std::iter::once(&routed.prelude)
                .chain(routed.passes.iter().filter_map(|pass| pass.stack.as_ref()))
            {
                for &i in &stack.schedule {
                    ready[i] = false;
                }
            }
            pipeline.prefetch(model, &ready)?;
        }
        grad_hidden = backward_routed(
            &gpu,
            model,
            routed,
            grad_hidden,
            &mut grad_norms,
            grad_memory.as_mut(),
            prefetch,
        )?;
    }
    if let Some(quantiles) = cache.depth_quantiles() {
        model.move_thresholds_to(&quantiles);
    }

    {
        let embedding = model.embedding.weight.device.as_mut().ok_or_else(|| {
            NetworkError::Cuda("the embedding table is not resident on the device".into())
        })?;
        // The scatter is a pile of atomic adds, so it needs real zeros under it.
        // A frozen table has no buffer to scatter into and nothing that would
        // read one.
        if !embedding.is_frozen() {
            embedding.clear_grad()?;
            gpu.scatter_negated(
                embedding.negated_grad_mut(),
                &grad_hidden,
                &cache.ids,
                rows,
                d_model,
            )?;
        }
    }

    // A standalone training step owns the cache. Enqueue its stream-ordered
    // releases while the GPU is still busy instead of after the first sync.
    // The separate backward API borrows its cache and can reuse it.
    drop(saved);
    let values = gpu.download(&grad_norms)?;
    Gpu::accumulate_host_grad(&mut model.final_norm.weight, &values[..d_model]);
    accumulate_block_norms(&mut model.blocks, &values, d_model);
    match grad_memory {
        Some(grads) => grads.finish(&gpu, &mut model.memory_fusions),
        None => Ok(Matrix::new(rows, width)),
    }
}

/// The routed loop passes and the prelude from the top down, as the host's
/// `depth_backward`: for an active token `out = in + g * L(in)`, so
/// `dL/dg = <dL/dout, L(in)>`, `dL/dL = g * dL/dout`, and `dL/dout` passes on.
/// Returns `dL/dinput` of the prelude.
fn backward_routed(
    gpu: &Gpu<'_>,
    model: &mut TransformerLm,
    routed: &Routed,
    mut grad: CudaSlice<f32>,
    grad_norms: &mut CudaSlice<f32>,
    mut grad_memory: Option<&mut MemoryGrads<'_>>,
    prefetch: Option<&mut crate::multi_gpu::pipeline::Window<'_>>,
) -> Result<CudaSlice<f32>, NetworkError> {
    if matches!(model.depth_policy(), crate::DepthPolicy::Random(_)) {
        return Err(NetworkError::InvalidConfig(
            "DepthPolicy::Random is for evaluation; train with Threshold, TopK or Fixed".into(),
        ));
    }
    let alpha = model.config.mor.as_ref().expect("depth routing").alpha;
    let (rows, d_model) = (routed.prelude.rows, model.config.d_model);
    for (pass, depth) in routed.passes.iter().enumerate().rev() {
        if pass == 0 && model.config.direct_first() {
            let Some(stack) = &depth.stack else { continue };
            grad = backward_stack(
                gpu,
                &mut model.blocks,
                stack,
                grad,
                None,
                grad_norms,
                grad_memory.as_deref_mut(),
            )?;
            continue;
        }
        let mut grad_logits = depth.aux_grad.clone();
        let mut grad_input = match (&depth.stack, &depth.output) {
            (Some(stack), Some(output)) => {
                let mut grad_gate = gpu.zeros(rows)?;
                unsafe {
                    gpu.context
                        .stream
                        .launch_builder(&gpu.context.model.row_dot)
                        .arg(&mut grad_gate)
                        .arg(&routed.rows_of)
                        .arg(&grad)
                        .arg(&routed.rows_of)
                        .arg(output)
                        .arg(&(rows as i32))
                        .arg(&(d_model as i32))
                        .launch(warp_per_row_grid(rows))
                        .map_err(cuda_err("depth gate gradient kernel"))?;
                }
                let grad_gate = gpu.download(&grad_gate)?;
                for (row, &active) in depth.active.iter().enumerate() {
                    if active {
                        let gate = depth.gates[row];
                        // g = alpha * s, dg/dlogit = g * (1 - g / alpha).
                        grad_logits[row] += grad_gate[row] * gate * (1.0 - gate / alpha);
                    }
                }
                let mut grad_loop = gpu.zeros(rows * d_model)?;
                gpu.scatter_scaled(
                    &mut grad_loop,
                    &grad,
                    &routed.rows_of,
                    &depth.scale,
                    rows,
                    d_model,
                )?;
                backward_stack(
                    gpu,
                    &mut model.blocks,
                    stack,
                    grad_loop,
                    None,
                    grad_norms,
                    grad_memory.as_deref_mut(),
                )?
            }
            _ => gpu.zeros(rows * d_model)?,
        };
        gpu.axpby(&mut grad_input, &grad, rows * d_model, 1.0, 1.0)?;
        // The router: `dL/dinput += dL/dlogit w`, `dL/dw = sum dL/dlogit input`.
        let grad_logits = gpu.upload(&grad_logits)?;
        gemm_plain(
            gpu.context,
            &grad_logits,
            1,
            &depth.router,
            d_model,
            &mut grad_input,
            d_model,
            rows,
            d_model,
            1,
            1.0f32,
            1.0f32,
        )?;
        let router = &mut model.depth_routers[pass].weight;
        if !router.is_frozen() {
            let mut grad_router = gpu.zeros(d_model)?;
            gemm_lhs_transposed(
                gpu.context,
                &grad_logits,
                1,
                &depth.input,
                d_model,
                &mut grad_router,
                d_model,
                rows,
                1,
                d_model,
                1.0f32,
                0.0f32,
            )?;
            Gpu::accumulate_host_grad(router, &gpu.download(&grad_router)?);
        }
        grad = grad_input;
    }
    if let Some(pipeline) = prefetch {
        let mut ready = vec![true; model.blocks.len()];
        for &i in &routed.prelude.schedule {
            ready[i] = false;
        }
        pipeline.prefetch(model, &ready)?;
    }
    backward_stack(
        gpu,
        &mut model.blocks,
        &routed.prelude,
        grad,
        None,
        grad_norms,
        grad_memory,
    )
}

/// The final norm and two block norms per layer precede a packed tail of
/// variable-width MLA latent norms. Repeated passes add to the same ranges.
fn latent_start(count: usize, d_model: usize) -> usize {
    (1 + 2 * count) * d_model
}
fn latent_width(block: &TransformerBlock) -> usize {
    match &block.mixer {
        Mixer::Mla(mla) => mla.config().kv_rank,
        _ => 0,
    }
}
fn norm_size(blocks: &[TransformerBlock], d_model: usize) -> usize {
    latent_start(blocks.len(), d_model) + blocks.iter().map(latent_width).sum::<usize>()
}

/// The mixer half of [`decode_block`]: from the normed new rows to the branch
/// added onto `residual`, extending `cache` with them. `write_only` extends
/// the cache or state and stops: no query, scores or output, and `residual`
/// is left alone.
#[allow(clippy::too_many_arguments)]
fn decode_mixer(
    gpu: &Gpu<'_>,
    block: &TransformerBlock,
    normed: &Act,
    residual: &mut CudaSlice<f32>,
    cache: &mut CudaSlice<f32>,
    recurrent: Option<&mut crate::gpu_gated_delta::DecodeState>,
    narrow_cache: bool,
    offset: usize,
    base: usize,
    sequences: usize,
    rows: usize,
    valid: &CudaSlice<i32>,
    slots: &CudaSlice<i32>,
    padding: Option<&CudaSlice<i32>>,
    lead: &[usize],
    write_only: bool,
) -> Result<(), NetworkError> {
    if let (Mixer::GatedDelta(layer), Some(state)) = (&block.mixer, recurrent) {
        let gdn = gated_delta_gpu(gpu)?;
        let input = gpu.widened(normed, rows * layer.d_model())?;
        let Some(output) = gdn.decode(layer, &input, rows, sequences, valid, state, write_only)?
        else {
            return Ok(());
        };
        return gpu.axpby(
            residual,
            &output,
            rows * layer.d_model(),
            block.residual_scale,
            1.0,
        );
    }
    if let Mixer::Mla(mla) = &block.mixer {
        return decode_mla(
            gpu,
            block,
            mla,
            normed,
            residual,
            cache,
            narrow_cache,
            offset,
            sequences,
            rows,
            slots,
            lead,
            write_only,
        );
    }
    let Mixer::Attention(attention) = &block.mixer else {
        return Err(unsupported_mixer(&block.mixer));
    };
    let d_model = attention.d_model();
    let heads = attention.num_heads();
    let kv_heads = attention.num_kv_heads();
    let head_dim = attention.head_dim();
    let scale = (head_dim as f32).sqrt().recip();
    let query_width = heads * head_dim;
    let kv_width = kv_heads * head_dim;
    let qkv_width = query_width + 2 * kv_width;
    let key_base = query_width;
    let value_base = query_width + kv_width;
    let queries = rows / sequences;
    // A window cache holds the positions from `base` on: the rotary tables
    // take the absolute position, every cache index the one past `base`.
    let position = offset;
    let offset = offset - base;
    let slots = slots.slice(base * sequences..);
    let padding = padding.map(|flags| flags.slice(base * sequences..));
    let lead: Vec<usize> = lead.iter().map(|&pad| pad.saturating_sub(base)).collect();
    let window = attention.window().unwrap_or(0) as i32;
    let history = offset + queries;
    // One sequence's consecutive positions are `sequences` rows apart.
    let row_stride = sequences * qkv_width;
    let narrow = gpu.context.mixed_precision;
    // A narrow cache keeps BF16 `[key, value]` rows, so the new rows are
    // projected into scratch and their keys and values stored after RoPE.
    let mut scratch = if narrow_cache {
        Some(gpu.uninit(rows * qkv_width)?)
    } else {
        None
    };
    let start = if narrow_cache {
        0
    } else {
        offset * sequences * qkv_width
    };

    // `decode` has lent the context its `PackMemo`, so after the first token
    // every `pack` here and in the feed forward is a lookup.
    let qkv_weights = gpu.decode_pack(
        &[&attention.query, &attention.key, &attention.value],
        narrow,
    )?;
    gpu.project(
        &qkv_weights,
        qkv_width,
        d_model,
        &normed.all(),
        narrow,
        &mut scratch.as_mut().unwrap_or(cache).slice_mut(start..),
        rows,
        0.0,
    )?;

    // The tables are indexed by position, so starting them at `offset` and
    // dividing the row by `sequences` rotates row `r` as its position.
    let tables = gpu.rope_tables(&attention.rope)?;
    let half = head_dim / 2;
    // A write still projects the queries, packed with the keys
    // and values; split the pack if write-only decode time shows it.
    let rotated: &[_] = if write_only {
        &[(kv_heads, key_base)]
    } else {
        &[(heads, 0), (kv_heads, key_base)]
    };
    for &(count, base) in rotated {
        let elements = rows * count * half;
        unsafe {
            gpu.context
                .stream
                .launch_builder(&gpu.context.model.rope)
                .arg(&mut scratch.as_mut().unwrap_or(cache).slice_mut(start..))
                .arg(&tables.cos.slice(position * half..))
                .arg(&tables.sin.slice(position * half..))
                .arg(&(rows as i32))
                .arg(&(count as i32))
                .arg(&(head_dim as i32))
                .arg(&(queries as i32))
                .arg(&1.0f32)
                .arg(&(qkv_width as i32))
                .arg(&(base as i32))
                .arg(&0i32)
                .arg(&(sequences as i32))
                .launch(cfg(elements))
                .map_err(cuda_err("RoPE kernel"))?;
        }
    }

    if let Some(scratch) = &scratch {
        let cols = 2 * kv_width;
        unsafe {
            gpu.context
                .stream
                .launch_builder(&gpu.context.model.store_rows)
                .arg(scratch)
                .arg(&mut cache.slice_mut(offset * sequences * kv_width..))
                .arg(&(rows as i32))
                .arg(&(cols as i32))
                .arg(&(qkv_width as i32))
                .arg(&(key_base as i32))
                .arg(&(cols as i32))
                .arg(&1i32)
                .launch(cfg(rows * cols))
                .map_err(cuda_err("KV store kernel"))?;
        }
    }
    if write_only {
        return Ok(());
    }

    // A single new row per sequence, the common decode step, runs one fused
    // kernel per layer. Several rows (a prompt, a speculative check) take the
    // three-kernel path below.
    const THREADS: usize = 256;
    const FUSED_ROWS: usize = 16;
    let group = heads / kv_heads;
    // Only the fused path writes `merged` narrow; the cuBLAS path below
    // accumulates into FP32.
    let fused = queries <= FUSED_ROWS && head_dim <= THREADS && group <= DECODE_GROUP;
    // Several new rows under mixed precision take the training flash kernel
    // instead of a `[queries, history]` score matrix a head. Over an FP32
    // cache it reads a BF16 copy of the whole history, which a later turn of
    // fewer than about 128 rows does not earn back.
    let flash = gpu.context.flash.as_ref().filter(|_| {
        !fused
            && queries > 1
            && (narrow_cache || offset == 0 || queries >= 128)
            && crate::cuda_flash::eligible(narrow, head_dim)
    });
    let mut merged = gpu.act(rows * query_width, (fused || flash.is_some()) && narrow)?;
    if let Some(flash) = flash {
        // One launch a sequence over its real positions: its rows are
        // `sequences` rows apart, which the kernel takes as rows `sequences`
        // times as wide. Padding rows get zeros, so no later kernel reads
        // garbage from them.
        // Over a narrow cache the queries are the new rows in scratch and
        // keys and values are read in place; otherwise both come from a BF16
        // copy of the whole history.
        let (qkv, first_query, key_width, key_base, value_base) = if let Some(scratch) = &scratch {
            let qkv = gpu.narrowed(&scratch.slice(..), rows * qkv_width, true)?;
            (qkv, 0, 2 * kv_width, 0, kv_width)
        } else {
            let cached = history * sequences * qkv_width;
            let qkv = gpu.narrowed(&cache.slice(..cached), cached, true)?;
            (qkv, offset * sequences, qkv_width, key_base, value_base)
        };
        let mut log_sum_exp = gpu.uninit(heads * queries)?;
        let forward = &flash.width(head_dim).forward;
        if lead.iter().any(|&pad| pad > offset) {
            gpu.context
                .stream
                .memset_zeros(merged.destination())
                .map_err(cuda_err("attention output clear"))?;
        }
        for (seq, &pad) in lead.iter().enumerate() {
            // Padding among the new rows, which only a first prompt has.
            let skipped = pad.saturating_sub(offset);
            let length = queries - skipped;
            let query_row = first_query + skipped * sequences + seq;
            let key_row = pad * sequences + seq;
            // A narrow cache row is `kv_width` slots of BF16 pairs. The
            // kernel takes a bare pointer, so the copy's bytes go in as an
            // empty view of the same address.
            let keys = if narrow_cache {
                cache.slice(key_row * kv_width..)
            } else {
                let bytes = qkv.bytes.slice(key_row * qkv_width * 2..);
                // SAFETY: a zero-length view reads nothing.
                unsafe { bytes.transmute(0) }.expect("an empty view fits")
            };
            // One more than the key position of the first query, which the
            // kernel takes as a causal mask shifted that far.
            let causal = offset + skipped - pad + 1;
            unsafe {
                gpu.context
                    .stream
                    .launch_builder(forward)
                    .arg(&qkv.bytes.slice(query_row * qkv_width * 2..))
                    .arg(&keys)
                    .arg(
                        &mut merged
                            .bytes
                            .slice_mut((skipped * sequences + seq) * query_width * 2..),
                    )
                    .arg(&mut log_sum_exp)
                    .arg(&(length as i32))
                    .arg(&((history - pad) as i32))
                    .arg(&(row_stride as i32))
                    .arg(&((sequences * key_width) as i32))
                    .arg(&((sequences * query_width) as i32))
                    .arg(&(key_base as i32))
                    .arg(&(value_base as i32))
                    .arg(&(group as i32))
                    .arg(&(queries as i32))
                    .arg(&scale)
                    .arg(&(causal as i32))
                    .arg(&NULL)
                    .arg(&window)
                    .launch(cudarc::driver::LaunchConfig {
                        grid_dim: (
                            length.div_ceil(crate::cuda_flash::TILE) as u32,
                            heads as u32,
                            1,
                        ),
                        block_dim: (crate::cuda_flash::THREADS, 1, 1),
                        shared_mem_bytes: crate::cuda_flash::forward_shared_bytes(head_dim),
                    })
                    .map_err(cuda_err("prompt attention kernel"))?;
            }
        }
    } else if fused {
        // Chunks wholly before the first row's window, which every later
        // row's window starts at or after.
        let skip = match attention.window() {
            Some(window) => (history - queries + 1).saturating_sub(window) / DECODE_CHUNK,
            None => 0,
        };
        let chunks = history.div_ceil(DECODE_CHUNK) - skip;
        let mut partial = gpu.uninit(heads * rows * chunks * (head_dim + 2))?;
        let (queries_in, kv_row, key_base, value_base) = match &scratch {
            Some(scratch) => (scratch.slice(..), 2 * kv_width, 0, kv_width),
            None => (cache.slice(start..), qkv_width, key_base, value_base),
        };
        unsafe {
            gpu.context
                .stream
                .launch_builder(&gpu.context.model.decode_attention)
                .arg(&queries_in)
                .arg(&*cache)
                .arg(&mut partial)
                .arg(&slots)
                .arg(&(history as i32))
                .arg(&(queries as i32))
                .arg(&(sequences as i32))
                .arg(&(qkv_width as i32))
                .arg(&(kv_row as i32))
                .arg(&(head_dim as i32))
                .arg(&(group as i32))
                .arg(&(key_base as i32))
                .arg(&(value_base as i32))
                .arg(&scale)
                .arg(&i32::from(narrow_cache))
                .arg(&window)
                .arg(&(skip as i32))
                .launch(cudarc::driver::LaunchConfig {
                    grid_dim: (kv_heads as u32, rows as u32, chunks as u32),
                    block_dim: (THREADS as u32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(cuda_err("decode attention kernel"))?;
            gpu.context
                .stream
                .launch_builder(&gpu.context.model.decode_attention_merge)
                .arg(&partial)
                .arg(merged.destination())
                .arg(&(chunks as i32))
                .arg(&(head_dim as i32))
                .arg(&(query_width as i32))
                .arg(&i32::from(fused && narrow))
                .launch(cudarc::driver::LaunchConfig {
                    grid_dim: (heads as u32, rows as u32, 1),
                    block_dim: (head_dim.next_multiple_of(32) as u32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(cuda_err("decode attention merge kernel"))?;
        }
    } else {
        if narrow_cache {
            // `RUSTING_BRAIN_NO_FLASH` set after the cache was made.
            return Err(unsupported(
                "a BF16 key-value cache without flash attention",
            ));
        }
        // Keys before the first row's window score for no row: start the
        // keys there, as the fused path skips its chunks.
        let skipped = match attention.window() {
            Some(window) => (offset + 1).saturating_sub(window),
            None => 0,
        };
        let (history, offset) = (history - skipped, offset - skipped);
        let keys = skipped * row_stride;
        let padding = padding.map(|flags| flags.slice(skipped * sequences..));
        #[cfg(test)]
        SCORED_HISTORY.set(SCORED_HISTORY.get().max(history));
        // Scores are `[heads, sequences, queries, history]`.
        let block_scores = queries * history;
        let mut scores = gpu.uninit(heads * sequences * block_scores)?;
        for head in 0..heads {
            let kv_base = (head / group) * head_dim;
            gemm_rhs_transposed_batched(
                gpu.context,
                &cache.slice(start + head * head_dim..),
                row_stride,
                &cache.slice(keys + key_base + kv_base..),
                row_stride,
                &mut scores.slice_mut(head * sequences * block_scores..),
                history,
                queries,
                history,
                head_dim,
                scale,
                0.0,
                sequences,
                qkv_width,
                qkv_width,
                block_scores,
            )?;
        }
        if let Some(slots) = &padding {
            let rows = heads * rows;
            unsafe {
                gpu.context
                    .stream
                    .launch_builder(&gpu.context.model.mask_padding)
                    .arg(&mut scores)
                    .arg(slots)
                    .arg(&(rows as i32))
                    .arg(&(history as i32))
                    .arg(&(queries as i32))
                    .arg(&(sequences as i32))
                    .arg(&(offset as i32))
                    .launch(cfg(rows * history))
                    .map_err(cuda_err("padding mask kernel"))?;
            }
        }
        let mask = FlashMask {
            valid: None,
            window: window as usize,
        };
        gpu.attention_mask(
            &mut scores,
            None,
            mask,
            heads * rows,
            history,
            queries,
            sequences,
            offset,
        )?;
        let mut log_sum_exp = gpu.uninit(heads * rows)?;
        gpu.attention_softmax(
            &mut scores,
            &mut log_sum_exp,
            heads * rows,
            history,
            true,
            queries,
            offset,
        )?;
        {
            let mut wide = merged.wide_mut();
            for head in 0..heads {
                let kv_base = (head / group) * head_dim;
                gemm_plain_batched(
                    gpu.context,
                    &scores.slice(head * sequences * block_scores..),
                    history,
                    &cache.slice(keys + value_base + kv_base..),
                    row_stride,
                    &mut wide.slice_mut(head * head_dim..),
                    sequences * query_width,
                    queries,
                    head_dim,
                    history,
                    1.0,
                    0.0,
                    sequences,
                    block_scores,
                    qkv_width,
                    query_width,
                )?;
            }
        }
    }
    let residual_scale = block.residual_scale;
    let output_weight = gpu.decode_pack(&[&attention.output], merged.is_narrow())?;
    let mut branch = gpu.branch(residual_scale, rows * d_model)?;
    gpu.project(
        &output_weight,
        d_model,
        query_width,
        &merged.all(),
        merged.is_narrow(),
        &mut branch.as_mut().unwrap_or(&mut *residual).slice_mut(..),
        rows,
        1.0,
    )?;
    gpu.join(&mut *residual, branch, residual_scale, rows * d_model)?;
    Ok(())
}

/// An MLA layer's decode step over `rows` new rows: their latents and rope
/// keys go into `cache` at `offset` (BF16 when `narrow_cache`), then every
/// row attends.
///
/// A few rows a sequence (a decode step, a speculative check) take the
/// absorbed form, which reads the cached `C` and `k_r` and never expands keys
/// or values, split over the history so that a long one fills the card. A
/// prompt under mixed precision expands the whole history's keys and values
/// with one GEMM instead and runs the training flash kernel, which is
/// tensor-core work rather than a scalar pass per query row.
#[allow(clippy::too_many_arguments)]
fn decode_mla(
    gpu: &Gpu<'_>,
    block: &TransformerBlock,
    mla: &crate::mla::Mla,
    normed: &Act,
    residual: &mut CudaSlice<f32>,
    cache: &mut CudaSlice<f32>,
    narrow_cache: bool,
    offset: usize,
    sequences: usize,
    rows: usize,
    slots: &CudaSlice<i32>,
    lead: &[usize],
    write_only: bool,
) -> Result<(), NetworkError> {
    let config = mla.config();
    let (heads, content, rope_dim, value_dim, rank) = (
        config.n_heads,
        config.content_dim,
        config.rope_dim,
        config.value_dim,
        config.kv_rank,
    );
    let d_model = mla.query.weight.value.cols;
    let head_dim = content + rope_dim;
    let query_width = heads * head_dim;
    let query_rope_width = query_width + rope_dim;
    let width = rank + rope_dim;
    let queries = rows / sequences;
    let history = offset + queries;
    if history > mla.rope.max_seq_len() {
        return Err(NetworkError::SequenceTooLong {
            length: history,
            max_seq_len: mla.rope.max_seq_len(),
        });
    }
    let narrow = gpu.context.mixed_precision;

    let mut query_rope = gpu.uninit(rows * query_rope_width)?;
    let weights = gpu.decode_pack(&[&mla.query, &mla.rope_key], narrow)?;
    gpu.project(
        &weights,
        query_rope_width,
        d_model,
        &normed.all(),
        narrow,
        &mut query_rope.slice_mut(..),
        rows,
        0.0,
    )?;
    let mut latent_raw = gpu.uninit(rows * rank)?;
    let weights = gpu.decode_pack(&[&mla.down], narrow)?;
    gpu.project(
        &weights,
        rank,
        d_model,
        &normed.all(),
        narrow,
        &mut latent_raw.slice_mut(..),
        rows,
        0.0,
    )?;
    let norm_weight = gpu.decode_norm(&mla.latent_norm.weight.value.data)?;
    let (latent, _, _) = gpu.rmsnorm(
        &latent_raw,
        &norm_weight.wide(),
        rows,
        rank,
        mla.latent_norm.eps,
        false,
        false,
    )?;

    // RoPE on each head's `q_r` and the shared `k_r`, row `r` at position
    // `offset + r / sequences`.
    let tables = gpu.rope_tables(&mla.rope)?;
    let half = rope_dim / 2;
    for head in 0..=heads {
        let base = if head == heads {
            query_width
        } else {
            head * head_dim + content
        };
        unsafe {
            gpu.context
                .stream
                .launch_builder(&gpu.context.model.rope)
                .arg(&mut query_rope)
                .arg(&tables.cos.slice(offset * half..))
                .arg(&tables.sin.slice(offset * half..))
                .arg(&(rows as i32))
                .arg(&1i32)
                .arg(&(rope_dim as i32))
                .arg(&(queries as i32))
                .arg(&1.0f32)
                .arg(&(query_rope_width as i32))
                .arg(&(base as i32))
                .arg(&0i32)
                .arg(&(sequences as i32))
                .launch(cfg(rows * half))
                .map_err(cuda_err("RoPE kernel"))?;
        }
    }

    // `[C | k_r]` of the new rows into the cache. A narrow cache holds two
    // values an `f32` slot, and `rank` and `width` are even there.
    let slot = |element: usize| if narrow_cache { element / 2 } else { element };
    let first = offset * sequences * width;
    for (source, source_width, source_offset, cols, column) in [
        (&latent.wide(), rank, 0, rank, 0),
        (
            &query_rope.slice(..),
            query_rope_width,
            query_width,
            rope_dim,
            rank,
        ),
    ] {
        unsafe {
            gpu.context
                .stream
                .launch_builder(&gpu.context.model.store_rows)
                .arg(source)
                .arg(&mut cache.slice_mut(slot(first + column)..))
                .arg(&(rows as i32))
                .arg(&(cols as i32))
                .arg(&(source_width as i32))
                .arg(&(source_offset as i32))
                .arg(&(width as i32))
                .arg(&i32::from(narrow_cache))
                .launch(cfg(rows * cols))
                .map_err(cuda_err("MLA cache store kernel"))?;
        }
    }
    // A read-only row of a routed pass writes its key and is no query.
    // Still projects the queries it drops, one packed GEMM with
    // the rope key; split the pack if write steps show up in a profile.
    if write_only {
        return Ok(());
    }

    const FUSED_ROWS: usize = 16;
    let scale = (head_dim as f32).sqrt().recip();
    let flash = gpu.context.flash.as_ref().filter(|_| {
        queries > FUSED_ROWS
            && value_dim == head_dim
            && crate::cuda_flash::eligible(narrow, head_dim)
    });
    let mut merged = gpu.act(rows * heads * value_dim, flash.is_some())?;
    if let Some(flash) = flash {
        // Keys `[k_n,h ; k_r]` and values of every cached position, BF16,
        // as the training forward lays them out.
        let cached = history * sequences;
        let mut latents = gpu.act(cached * rank, true)?;
        copy_rows(
            gpu,
            &mut latents,
            (rank, 0, 0),
            &cache.slice(..),
            narrow_cache,
            (width, 0, 0),
            cached,
            1,
            rank,
        )?;
        let up_width = heads * (content + value_dim);
        let mut up = gpu.act(cached * up_width, false)?;
        let weights = gpu.decode_pack(&[&mla.key_up, &mla.value_up], true)?;
        gpu.project(
            &weights,
            up_width,
            rank,
            &latents.all(),
            true,
            &mut up.wide_mut(),
            cached,
            0.0,
        )?;
        drop(latents);
        let kv_width = 2 * query_width;
        let mut kv = gpu.act(cached * kv_width, true)?;
        let up = up.wide();
        let cache_view = cache.slice(..);
        for (dst_at, source, source_narrow, src_at, groups, len) in [
            (
                (kv_width, 0, head_dim),
                &up,
                false,
                (up_width, 0, content),
                heads,
                content,
            ),
            (
                (kv_width, content, head_dim),
                &cache_view,
                narrow_cache,
                (width, rank, 0),
                heads,
                rope_dim,
            ),
            (
                (kv_width, query_width, 0),
                &up,
                false,
                (up_width, heads * content, 0),
                1,
                query_width,
            ),
        ] {
            copy_rows(
                gpu,
                &mut kv,
                dst_at,
                source,
                source_narrow,
                src_at,
                cached,
                groups,
                len,
            )?;
        }
        let mut query = gpu.act(rows * query_width, true)?;
        copy_rows(
            gpu,
            &mut query,
            (query_width, 0, 0),
            &query_rope.slice(..),
            false,
            (query_rope_width, 0, 0),
            rows,
            1,
            query_width,
        )?;

        // One launch a sequence over its real positions, as the attention
        // prompt path does: a sequence's rows are `sequences` rows apart, and
        // padding rows get zeros.
        let mut log_sum_exp = gpu.uninit(heads * queries)?;
        let forward = &flash.width(head_dim).forward;
        if lead.iter().any(|&pad| pad > offset) {
            gpu.context
                .stream
                .memset_zeros(merged.destination())
                .map_err(cuda_err("MLA output clear"))?;
        }
        for (seq, &pad) in lead.iter().enumerate() {
            let skipped = pad.saturating_sub(offset);
            let length = queries - skipped;
            if length == 0 {
                continue;
            }
            let query_row = skipped * sequences + seq;
            let key_row = pad * sequences + seq;
            let causal = offset + skipped - pad + 1;
            unsafe {
                gpu.context
                    .stream
                    .launch_builder(forward)
                    .arg(&query.at(query_row * query_width))
                    .arg(&kv.at(key_row * kv_width))
                    .arg(&mut merged.bytes.slice_mut(query_row * query_width * 2..))
                    .arg(&mut log_sum_exp)
                    .arg(&(length as i32))
                    .arg(&((history - pad) as i32))
                    .arg(&((sequences * query_width) as i32))
                    .arg(&((sequences * kv_width) as i32))
                    .arg(&((sequences * query_width) as i32))
                    .arg(&0i32)
                    .arg(&(query_width as i32))
                    .arg(&1i32)
                    .arg(&(queries as i32))
                    .arg(&scale)
                    .arg(&(causal as i32))
                    .arg(&NULL)
                    .arg(&0i32)
                    .launch(cudarc::driver::LaunchConfig {
                        grid_dim: (
                            length.div_ceil(crate::cuda_flash::TILE) as u32,
                            heads as u32,
                            1,
                        ),
                        block_dim: (crate::cuda_flash::THREADS, 1, 1),
                        shared_mem_bytes: crate::cuda_flash::forward_shared_bytes(head_dim),
                    })
                    .map_err(cuda_err("MLA prompt attention kernel"))?;
            }
        }
    } else {
        // Chunks of whole score tiles, as many as the history has, held to
        // a scratch budget when many rows ask at once.
        const TILE: usize = 256;
        const BUDGET_BYTES: usize = 64 << 20;
        let per_chunk = rows * heads * (rank + 2) * size_of::<f32>();
        let chunks = history
            .div_ceil(TILE)
            .min((BUDGET_BYTES / per_chunk).max(1));
        let span = history.div_ceil(chunks).next_multiple_of(TILE);
        let chunks = history.div_ceil(span);
        let mut partial = gpu.uninit(rows * heads * chunks * (rank + 2))?;
        let key_up = device_of(&mla.key_up)?.value();
        // The query through `W_UK` once, not once a chunk.
        let mut absorbed = gpu.uninit(rows * heads * rank)?;
        unsafe {
            gpu.context
                .stream
                .launch_builder(&gpu.context.model.mla_absorb)
                .arg(&query_rope)
                .arg(key_up)
                .arg(&mut absorbed)
                .arg(&(content as i32))
                .arg(&(rope_dim as i32))
                .arg(&(rank as i32))
                .arg(&(query_rope_width as i32))
                .launch(cudarc::driver::LaunchConfig {
                    grid_dim: (heads as u32, rows as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(cuda_err("MLA absorb kernel"))?;
        }
        #[cfg(test)]
        let absorb_per_chunk = MLA_ABSORB_PER_CHUNK.get();
        #[cfg(not(test))]
        let absorb_per_chunk = false;
        unsafe {
            let mut launch = gpu
                .context
                .stream
                .launch_builder(&gpu.context.model.mla_decode);
            launch.arg(&query_rope).arg(key_up);
            if absorb_per_chunk {
                launch.arg(&NULL);
            } else {
                launch.arg(&absorbed);
            }
            launch
                .arg(&*cache)
                .arg(slots)
                .arg(&mut partial)
                .arg(&(history as i32))
                .arg(&(queries as i32))
                .arg(&(sequences as i32))
                .arg(&(content as i32))
                .arg(&(rope_dim as i32))
                .arg(&(rank as i32))
                .arg(&(query_rope_width as i32))
                .arg(&scale)
                .arg(&(span as i32))
                .arg(&i32::from(narrow_cache))
                .launch(cudarc::driver::LaunchConfig {
                    grid_dim: (heads as u32, chunks as u32, rows as u32),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: ((2 * rank + TILE) * size_of::<f32>()) as u32,
                })
                .map_err(cuda_err("MLA decode kernel"))?;
            gpu.context
                .stream
                .launch_builder(&gpu.context.model.mla_decode_merge)
                .arg(&partial)
                .arg(device_of(&mla.value_up)?.value())
                .arg(&mut merged.wide_mut())
                .arg(&(chunks as i32))
                .arg(&(rank as i32))
                .arg(&(value_dim as i32))
                .launch(cudarc::driver::LaunchConfig {
                    grid_dim: (heads as u32, rows as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: (rank * size_of::<f32>()) as u32,
                })
                .map_err(cuda_err("MLA decode merge kernel"))?;
        }
    }

    let residual_scale = block.residual_scale;
    let output_weight = gpu.decode_pack(&[&mla.output], merged.is_narrow())?;
    let mut branch = gpu.branch(residual_scale, rows * d_model)?;
    gpu.project(
        &output_weight,
        d_model,
        heads * value_dim,
        &merged.all(),
        merged.is_narrow(),
        &mut branch.as_mut().unwrap_or(&mut *residual).slice_mut(..),
        rows,
        1.0,
    )?;
    gpu.join(&mut *residual, branch, residual_scale, rows * d_model)
}

/// The `strided_copy` kernel from any device buffer into `dst`: `groups`
/// slices of `len` a row, `(stride, start, group stride)` on each side, the
/// source BF16 when `src_narrow`.
#[allow(clippy::too_many_arguments)]
fn copy_rows<T: cudarc::driver::DeviceRepr>(
    gpu: &Gpu<'_>,
    dst: &mut Act,
    dst_at: (usize, usize, usize),
    src: &CudaView<'_, T>,
    src_narrow: bool,
    src_at: (usize, usize, usize),
    rows: usize,
    groups: usize,
    len: usize,
) -> Result<(), NetworkError> {
    let dst_narrow = dst.flag();
    unsafe {
        gpu.context
            .stream
            .launch_builder(&gpu.context.model.strided_copy)
            .arg(dst.destination())
            .arg(src)
            .arg(&(rows as i32))
            .arg(&(groups as i32))
            .arg(&(len as i32))
            .arg(&(dst_at.0 as i32))
            .arg(&(dst_at.1 as i32))
            .arg(&(dst_at.2 as i32))
            .arg(&(src_at.0 as i32))
            .arg(&(src_at.1 as i32))
            .arg(&(src_at.2 as i32))
            .arg(&dst_narrow)
            .arg(&i32::from(src_narrow))
            .arg(&0i32)
            .launch(cfg(rows * groups * len))
            .map_err(cuda_err("MLA strided copy kernel"))?;
    }
    Ok(())
}

fn norm_slot(index: usize) -> (usize, usize) {
    (1 + 2 * index, 2 + 2 * index)
}

#[allow(clippy::too_many_arguments)]
fn backward_block(
    gpu: &Gpu<'_>,
    block: &mut TransformerBlock,
    cache: &BlockCache,
    grad_output: &CudaSlice<f32>,
    grad_output_act: Option<&Act>,
    output_operand: Option<bool>,
    batch: &GpuStack,
    grad_norms: &mut CudaSlice<f32>,
    index: usize,
    latent_offset: usize,
) -> Result<(CudaSlice<f32>, Option<Act>), NetworkError> {
    let rows = batch.rows;
    let d_model = block.d_model();
    let (attention_slot, feed_forward_slot) = norm_slot(index);

    // A branch reads the upstream gradient times its residual scale.
    // Everything behind it is linear in that gradient, so its weights and its
    // input pick the factor up from here, while a routed layer's auxiliary
    // losses, which never crossed the scaled add, do not.
    let residual_scale = block.residual_scale;
    // A routed loop pass ran its feed forward on the active rows gathered,
    // so its backward reads their upstream gradient gathered too.
    let ffn_rows = batch.compact.as_ref().map_or(rows, |compact| compact.count);
    let ffn_tokens = batch
        .compact
        .as_ref()
        .map_or(batch.valid_tokens, |compact| compact.count);
    let ffn_len = ffn_rows * d_model;
    let gathered = match &batch.compact {
        Some(compact) => {
            let mut gathered = gpu.uninit(ffn_len)?;
            gpu.gather(
                &mut gathered.slice_mut(..),
                &grad_output.slice(..),
                &compact.rows_of,
                ffn_rows,
                d_model,
            )?;
            Some(gathered)
        }
        None => None,
    };
    let gathered_act = match (&gathered, grad_output_act) {
        (Some(gathered), Some(act)) => {
            Some(gpu.narrowed(&gathered.slice(..), ffn_len, act.is_narrow())?)
        }
        _ => None,
    };
    let (ffn_output, ffn_output_act) = match &gathered {
        Some(gathered) => (gathered, gathered_act.as_ref()),
        None => (grad_output, grad_output_act),
    };
    let scaled_output = gpu.scaled(ffn_output, ffn_len, residual_scale)?;
    let scaled_act = match (&scaled_output, ffn_output_act) {
        (Some(scaled), Some(act)) => {
            Some(gpu.narrowed(&scaled.slice(..), ffn_len, act.is_narrow())?)
        }
        _ => None,
    };
    let branch_output = scaled_output.as_ref().unwrap_or(ffn_output);
    let branch_act = scaled_act.as_ref().or(ffn_output_act);

    let mut grad_normed = match block.feed_forward {
        FeedForward::SwiGlu(_) => gpu.uninit(ffn_len)?,
        _ => gpu.zeros(ffn_len)?,
    };
    match (&mut block.feed_forward, &cache.feed_forward) {
        (FeedForward::SwiGlu(ffn), FfnCache::Dense(ffn_cache)) => backward_swiglu(
            gpu,
            ffn,
            ffn_cache,
            &cache.feed_forward_normed,
            branch_act.expect("a dense feed forward was handed its operand"),
            &mut grad_normed,
            ffn_rows,
        )?,
        (FeedForward::Moe(moe), FfnCache::Moe(moe_cache)) => backward_moe(
            gpu,
            moe,
            moe_cache,
            &cache.feed_forward_normed,
            branch_output,
            &mut grad_normed,
            ffn_tokens,
            &batch.pooled[index],
            ffn_rows,
        )?,
        (FeedForward::Gelu(_), _) => return Err(unsupported("a GELU MLP")),
        _ => {
            return Err(NetworkError::Cuda(
                "the device cache does not match the layer that produced it".into(),
            ));
        }
    }
    if let Some(compact) = &batch.compact {
        let mut scattered = gpu.zeros(rows * d_model)?;
        gpu.scatter(
            &mut scattered,
            &grad_normed,
            &compact.rows_of,
            ffn_rows,
            d_model,
        )?;
        grad_normed = scattered;
    }

    // The residual passes the upstream gradient through untouched alongside
    // the branch gradient, so it rides in the norm's backward kernel.
    let (grad_residual, grad_residual_act) = gpu.rmsnorm_backward(
        &cache.residual,
        &grad_normed,
        &cache.feed_forward_weight,
        &cache.feed_forward_inverse_rms,
        &mut grad_norms.slice_mut(feed_forward_slot * d_model..(feed_forward_slot + 1) * d_model),
        grad_output,
        true,
        Some(cache.mixer.grad_narrow()),
        rows,
        d_model,
    )?;
    let grad_residual_act = grad_residual_act.expect("a copy was asked for");
    let grad_residual_act = match gpu.scaled(&grad_residual, rows * d_model, residual_scale)? {
        Some(scaled) => {
            gpu.narrowed(&scaled.slice(..), rows * d_model, cache.mixer.grad_narrow())?
        }
        None => grad_residual_act,
    };

    let grad_attention_normed = backward_mixer(
        gpu,
        block,
        cache,
        &grad_residual_act,
        batch,
        grad_norms,
        latent_offset,
    )?;

    let (grad_input, grad_input_act) = gpu.rmsnorm_backward(
        &cache.input,
        &grad_attention_normed,
        &cache.attention_weight,
        &cache.attention_inverse_rms,
        &mut grad_norms.slice_mut(attention_slot * d_model..(attention_slot + 1) * d_model),
        &grad_residual,
        true,
        output_operand,
        rows,
        d_model,
    )?;

    Ok((grad_input, grad_input_act))
}

/// Attention backward, head by head, each head one batched GEMM per operand.
///
/// RoPE is orthogonal, so its backward pass is the same rotation applied with
/// the opposite sign, and the `1/sqrt(head_dim)` scale rides in the alpha of
/// the two GEMMs that read the score gradient.
fn backward_mixer(
    gpu: &Gpu<'_>,
    block: &mut TransformerBlock,
    cache: &BlockCache,
    grad_output: &Act,
    batch: &GpuStack,
    grad_norms: &mut CudaSlice<f32>,
    latent_offset: usize,
) -> Result<CudaSlice<f32>, NetworkError> {
    let _timer = crate::gpu_transformer::fp8_profile::section(
        &gpu.context.stream,
        match &block.mixer {
            Mixer::Attention(_) => "attn_bwd",
            Mixer::Mla(_) => "mla_bwd",
            Mixer::GatedDelta(_) => "gdn_bwd",
        },
    );
    match (&mut block.mixer, &cache.mixer) {
        (Mixer::Attention(attention), MixerCache::Attention(mixer)) => backward_attention(
            gpu,
            attention,
            mixer,
            &cache.attention_normed,
            grad_output,
            batch,
        ),
        (Mixer::GatedDelta(layer), MixerCache::GatedDelta(acts)) => {
            let gdn = gated_delta_gpu(gpu)?;
            let weights = if let Some(weights) = &acts.weights {
                weights.clone()
            } else {
                crate::gpu_transformer::fp8_weights::gated_delta(gpu, layer)?
            };
            let mut grads = weights.gradient_buffers(gpu, true)?;
            let grad_output = gpu
                .context
                .stream
                .clone_dtod(&grad_output.wide())
                .map_err(cuda_err("device copy"))?;
            let layout = crate::batch::Layout {
                seq_len: Some(batch.seq_len),
                valid: None,
            };
            // The block already owns the exact normalized input. Widen it
            // on demand instead of retaining a second copy in each mixer.
            let input = gpu.widened(&cache.attention_normed, batch.rows * weights.d_model)?;
            let grad_input = gdn.backward(
                &weights,
                &mut grads,
                Some(layer),
                &acts.acts,
                &input,
                &grad_output,
                batch.rows,
                layout,
            )?;
            Ok(grad_input)
        }
        (Mixer::Mla(mla), MixerCache::Mla(mixer)) => {
            let end = latent_offset + mla.config().kv_rank;
            crate::gpu_mla::backward(
                gpu,
                mla,
                mixer,
                &cache.attention_normed,
                grad_output,
                &mut grad_norms.slice_mut(latent_offset..end),
                padding(&batch.valid, batch.valid_tokens, batch.rows),
                batch.rows,
                batch.seq_len,
                batch.sequences,
            )
        }
        _ => Err(NetworkError::Cuda(
            "the device cache does not match the layer that produced it".into(),
        )),
    }
}

/// [`backward_mixer`] for attention.
fn backward_attention(
    gpu: &Gpu<'_>,
    attention: &mut crate::attention::MultiHeadAttention,
    cache: &AttentionCache,
    attention_normed: &Act,
    grad_output: &Act,
    batch: &GpuStack,
) -> Result<CudaSlice<f32>, NetworkError> {
    let rows = batch.rows;
    let seq_len = batch.seq_len;
    let sequences = batch.sequences;
    let d_model = attention.d_model();
    let heads = attention.num_heads();
    let kv_heads = attention.num_kv_heads();
    let head_dim = attention.head_dim();
    let causal = attention.is_causal();
    let group = heads / kv_heads;
    let scale = (head_dim as f32).sqrt().recip();
    let query_width = heads * head_dim;
    let kv_width = kv_heads * head_dim;
    let qkv_width = query_width + 2 * kv_width;
    let key_base = query_width;
    let value_base = query_width + kv_width;
    let mask = FlashMask {
        valid: padding(&batch.valid, batch.valid_tokens, rows),
        window: attention.window().unwrap_or(0),
    };

    // The output projection reads the upstream gradient twice; the norm that
    // produced it already wrote the operand copy both GEMMs read.
    let merged_narrow = cache.merged.is_narrow();
    debug_assert_eq!(grad_output.is_narrow(), merged_narrow);
    let grad_output_act = grad_output;
    // The fused backward kernels are the only readers that take it narrow,
    // and they run exactly when the forward pass wrote a narrow `merged`.
    let mut grad_merged = gpu.act(rows * query_width, merged_narrow)?;
    // Compact wide GQA reads the same dY for the output projection's
    // dX and dW. Quantize once and write the BF16 dX straight to Flash.
    if !(merged_narrow
        && matches!(d_model, 1536 | 2048 | 2560)
        && query_width == d_model
        && attention.output.lora.is_none()
        && crate::gpu_transformer::spark_fp8::backward_pair(
            gpu.context,
            &cache.output_weight.all(),
            &cache.merged.all(),
            &grad_output_act.all(),
            [None, None],
            // A narrow Act owns exactly one BF16 per element.
            &mut unsafe {
                grad_merged
                    .destination()
                    .transmute_mut::<bf16>(rows * query_width)
            }
            .expect("narrow output gradient"),
            &mut [device_of_mut(&mut attention.output)?],
            rows,
            0.0,
        )?)
    {
        gpu.linear_packed_backward_input(
            &cache.output_weight.all(),
            d_model,
            query_width,
            &grad_output_act.all(),
            merged_narrow,
            merged_narrow,
            grad_merged.destination(),
            rows,
            0.0,
        )?;
        gpu.accumulate_projection_grad(
            &mut attention.output,
            &grad_output_act.all(),
            &cache.merged.all(),
            merged_narrow,
            rows,
        )?;
    }

    // A carried chunk's core ran over each sequence's history and chunk
    // rows; the history rows' outputs reached nothing, so their gradient is
    // zero, and their keys and values are constants.
    let (core_rows, core_len, attended, grad_core, core_mask) = match &cache.joined {
        Some(joined) => (
            sequences * (joined.before + seq_len),
            joined.before + seq_len,
            &joined.merged,
            join_rows(
                gpu,
                &grad_merged,
                &[],
                joined.before,
                seq_len,
                sequences,
                query_width,
                0,
                0,
            )?,
            FlashMask {
                valid: Some(&joined.valid),
                window: mask.window,
            },
        ),
        None => (rows, seq_len, &cache.merged, grad_merged, mask),
    };
    let block_size = core_len * core_len;
    // The fused path, where the device can take it: the same three kernels
    // that replaced the forward softmax replace six passes over two
    // `[seq_len, seq_len]` buffers and four batched GEMMs here.
    // A narrow `qkv` is one only the fused kernels can read, and they write
    // one in turn, so the forward pass's choice decides the path here.
    let fused = gpu.context.flash.as_ref().filter(|_| cache.qkv.is_narrow());
    // The backward kernels read `qkv` and write `grad_qkv` in the same layout,
    // so the gradient is narrow exactly when the forward projection was.
    let narrow_qkv = cache.qkv.is_narrow();
    let mut grad_qkv = gpu.act(core_rows * qkv_width, narrow_qkv)?;
    if let Some(flash) = fused {
        let shape = FlashShape {
            rows: core_rows,
            seq_len: core_len,
            kv_len: core_len,
            sequences,
            heads,
            group,
            qkv_width,
            kv_width: qkv_width,
            query_width,
            key_base,
            value_base,
            causal,
        };
        let mut delta = gpu.uninit(heads * core_rows)?;
        // Every column of `grad_qkv` is written rather than accumulated: the
        // query gradient by the query-tile kernel, the key and value gradients
        // by the key-tile one, so there is nothing to clear first.
        gpu.flash_attention_backward_masked(
            flash,
            &cache.qkv,
            &cache.qkv,
            attended,
            &grad_core,
            &cache.log_sum_exp,
            &mut delta,
            &grad_qkv,
            &grad_qkv,
            shape,
            scale,
            core_mask,
        )?;
    } else {
        // The forward pass kept only the log-sum-exp, so the probabilities are
        // rebuilt here: one batched GEMM per head for the scores, then one
        // exponential per element. The matrix lives for this block's backward pass
        // alone rather than for the whole depth of the model.
        let qkv = cache.qkv.wide();
        let wide_grad_merged = grad_core.wide();
        let mut probabilities = gpu.uninit(heads * sequences * block_size)?;
        for head in 0..heads {
            let kv_base = (head / group) * head_dim;
            let query = qkv.slice(head * head_dim..);
            let key = qkv.slice(key_base + kv_base..);
            let mut scores = probabilities.slice_mut(head * sequences * block_size..);
            gemm_rhs_transposed_batched(
                gpu.context,
                &query,
                qkv_width,
                &key,
                qkv_width,
                &mut scores,
                core_len,
                core_len,
                core_len,
                head_dim,
                scale,
                0.0,
                sequences,
                core_len * qkv_width,
                core_len * qkv_width,
                block_size,
            )?;
        }
        // Masked scores rebuild as zero probabilities; a padding query's
        // log-sum-exp zeroes its whole row.
        gpu.attention_mask(
            &mut probabilities,
            None,
            core_mask,
            heads * sequences * core_len,
            core_len,
            core_len,
            sequences,
            0,
        )?;
        gpu.probs_from_lse(
            &mut probabilities,
            &cache.log_sum_exp,
            heads * sequences * core_len,
            core_len,
            causal,
        )?;

        // Every head overwrites its own slice of `grad_scores`, so the buffer does
        // not need clearing. `grad_values` does: query heads in a group accumulate
        // into the same key/value head.
        let mut grad_scores = gpu.uninit(heads * sequences * block_size)?;
        // The query slice is overwritten head by head, but the key and value
        // slices accumulate over every query head in a group, so the whole fused
        // buffer starts at zero.
        let mut grad_qkv = grad_qkv.wide_mut();
        gpu.context
            .stream
            .memset_zeros(&mut grad_qkv)
            .map_err(cuda_err("gradient clear"))?;
        for head in 0..heads {
            let kv_base = (head / group) * head_dim;
            let upstream = wide_grad_merged.slice(head * head_dim..);
            let value = qkv.slice(value_base + kv_base..);
            let mut scores = grad_scores.slice_mut(head * sequences * block_size..);
            gemm_rhs_transposed_batched(
                gpu.context,
                &upstream,
                query_width,
                &value,
                qkv_width,
                &mut scores,
                core_len,
                core_len,
                core_len,
                head_dim,
                1.0,
                0.0,
                sequences,
                core_len * query_width,
                core_len * qkv_width,
                block_size,
            )?;

            let head_probabilities = probabilities.slice(head * sequences * block_size..);
            let mut grad_value = grad_qkv.slice_mut(value_base + kv_base..);
            gemm_lhs_transposed_batched(
                gpu.context,
                &head_probabilities,
                core_len,
                &upstream,
                query_width,
                &mut grad_value,
                qkv_width,
                core_len,
                core_len,
                head_dim,
                1.0,
                1.0,
                sequences,
                block_size,
                core_len * query_width,
                core_len * qkv_width,
            )?;
        }

        gpu.softmax_backward(
            &mut grad_scores,
            &probabilities,
            heads * sequences * core_len,
            core_len,
            causal,
        )?;

        for head in 0..heads {
            let kv_base = (head / group) * head_dim;
            let scores = grad_scores.slice(head * sequences * block_size..);
            let key = qkv.slice(key_base + kv_base..);
            let mut grad_query = grad_qkv.slice_mut(head * head_dim..);
            gemm_plain_batched(
                gpu.context,
                &scores,
                core_len,
                &key,
                qkv_width,
                &mut grad_query,
                qkv_width,
                core_len,
                head_dim,
                core_len,
                scale,
                0.0,
                sequences,
                block_size,
                core_len * qkv_width,
                core_len * qkv_width,
            )?;

            let query = qkv.slice(head * head_dim..);
            let mut grad_key = grad_qkv.slice_mut(key_base + kv_base..);
            gemm_lhs_transposed_batched(
                gpu.context,
                &scores,
                core_len,
                &query,
                qkv_width,
                &mut grad_key,
                qkv_width,
                core_len,
                core_len,
                head_dim,
                scale,
                1.0,
                sequences,
                block_size,
                core_len * qkv_width,
                core_len * qkv_width,
            )?;
        }
    }

    let grad_qkv = match &cache.joined {
        Some(joined) => chunk_rows(gpu, &grad_qkv, joined.before, seq_len, sequences, qkv_width)?,
        None => grad_qkv,
    };
    let mut grad_qkv = grad_qkv;
    let tables = gpu.rope_tables(&attention.rope)?;
    for (column, heads) in [(0, heads), (key_base, kv_heads)] {
        match &cache.joined {
            Some(joined) => rope_at(
                gpu,
                &mut grad_qkv,
                &tables,
                &joined.offsets,
                seq_len,
                heads,
                head_dim,
                -1.0,
                qkv_width,
                column,
            )?,
            None => gpu.rope(
                &mut grad_qkv,
                &tables,
                rows,
                heads,
                head_dim,
                seq_len,
                -1.0,
                qkv_width,
                column,
            )?,
        }
    }

    // The fused kernels already wrote a narrow gradient; the fallback path's
    // batched GEMMs produce FP32, so that one still pays for a cast.
    let narrow = cache.qkv_weights.is_narrow();
    let grad_qkv = if narrow == narrow_qkv {
        grad_qkv
    } else {
        gpu.narrowed(&grad_qkv.wide(), rows * qkv_width, narrow)?
    };
    let mut grad_input = gpu.uninit(rows * d_model)?;
    if narrow
        && crate::gpu_transformer::spark_fp8::gqa_shape(d_model, qkv_width)
        && attention.query.lora.is_none()
        && attention.key.lora.is_none()
        && attention.value.lora.is_none()
        && crate::gpu_transformer::spark_fp8::backward_pair(
            gpu.context,
            &cache.qkv_weights.all(),
            &attention_normed.all(),
            &grad_qkv.all(),
            [None, None],
            &mut grad_input,
            &mut [
                device_of_mut(&mut attention.query)?,
                device_of_mut(&mut attention.key)?,
                device_of_mut(&mut attention.value)?,
            ],
            rows,
            0.0,
        )?
    {
        return Ok(grad_input);
    }
    gpu.linear_packed_backward_input(
        &cache.qkv_weights.all(),
        qkv_width,
        d_model,
        &grad_qkv.all(),
        narrow,
        false,
        &mut grad_input,
        rows,
        0.0,
    )?;
    gpu.accumulate_packed_projection_grad(
        &mut [
            &mut attention.query,
            &mut attention.key,
            &mut attention.value,
        ],
        &grad_qkv.all(),
        &attention_normed.all(),
        narrow,
        rows,
    )?;

    Ok(grad_input)
}

/// Compute the gate derivatives in FP32, reading both inputs in the
/// format chosen by the forward pass. Accumulate down weights in FP32.
fn backward_down<T: GateValue>(
    gpu: &Gpu<'_>,
    ffn: &mut SwiGlu,
    cache: &SwiGluCache,
    gate_up: &CudaSlice<T>,
    grad_output: &Act,
    rows: usize,
) -> Result<(Act, Option<CudaSlice<u32>>), NetworkError> {
    let narrow = grad_output.is_narrow();
    let inner = ffn.d_model();
    let width = ffn.d_ff();
    let down = cache
        .down
        .as_ref()
        .ok_or_else(|| NetworkError::Cuda("the SwiGLU cache has no down projection".into()))?;
    let hidden_peak = match &cache.gate_up {
        GateUp::Compact(_, peak) => Some(peak),
        GateUp::Full(_) | GateUp::Bf16(_) => None,
    };
    let mut grad_hidden = T::allocate(gpu, rows * width)?;
    if !(narrow
        && ffn.down.lora.is_none()
        && crate::gpu_transformer::spark_fp8::backward_pair(
            gpu.context,
            &down.all(),
            &cache.hidden.all(),
            &grad_output.all(),
            [hidden_peak, None],
            &mut grad_hidden,
            &mut [device_of_mut(&mut ffn.down)?],
            rows,
            0.0,
        )?)
    {
        gpu.linear_packed_backward_input(
            &down.all(),
            inner,
            width,
            &grad_output.all(),
            narrow,
            T::NARROW,
            &mut grad_hidden,
            rows,
            0.0,
        )?;
        gpu.accumulate_projection_grad(
            &mut ffn.down,
            &grad_output.all(),
            &cache.hidden.all(),
            narrow,
            rows,
        )?;
    }
    if hidden_peak.is_some() {
        let (grad, peak) = gpu.swiglu_peak(gate_up, Some(&grad_hidden), rows)?;
        return Ok((grad, Some(peak)));
    }
    Ok((
        gpu.swiglu_backward(gate_up, &grad_hidden, rows, width, narrow)?,
        None,
    ))
}

pub(crate) fn backward_swiglu(
    gpu: &Gpu<'_>,
    ffn: &mut SwiGlu,
    cache: &SwiGluCache,
    input: &Act,
    grad_output: &Act,
    grad_input: &mut CudaSlice<f32>,
    rows: usize,
) -> Result<(), NetworkError> {
    let _timer = crate::gpu_transformer::fp8_profile::section(&gpu.context.stream, "ffn_bwd");
    let width = ffn.d_ff();
    let inner = ffn.d_model();
    let narrow = input.is_narrow();
    debug_assert_eq!(grad_output.is_narrow(), narrow);
    let (grad_gate_up, peak) = match &cache.gate_up {
        GateUp::Full(gu) => backward_down(gpu, ffn, cache, gu, grad_output, rows)?,
        GateUp::Compact(gu, _) => backward_down(gpu, ffn, cache, gu, grad_output, rows)?,
        GateUp::Bf16(pair) => {
            let down = cache.down.as_ref().ok_or_else(|| {
                NetworkError::Cuda("the SwiGLU cache has no down projection".into())
            })?;
            let mut grad_hidden = gpu.act(rows * width, true)?;
            gpu.linear_packed_backward_input(
                &down.all(),
                inner,
                width,
                &grad_output.all(),
                true,
                true,
                grad_hidden.destination(),
                rows,
                0.,
            )?;
            gpu.accumulate_projection_grad(
                &mut ffn.down,
                &grad_output.all(),
                &cache.hidden.all(),
                true,
                rows,
            )?;
            let mut grad = gpu.act(rows * 2 * width, true)?;
            unsafe {
                gpu.context
                    .stream
                    .launch_builder(&gpu.context.model.swiglu_bf16_backward)
                    .arg(grad.destination())
                    .arg(&pair.bytes)
                    .arg(&grad_hidden.bytes)
                    .arg(&(rows as i32))
                    .arg(&((width / 4) as i32))
                    .launch(cfg(rows * width / 4))
                    .map_err(cuda_err("BF16 SwiGLU backward"))?;
            }
            (grad, None)
        }
    };

    // The fused projection *writes* `grad_input`, and in the MoE layer the
    // shared expert runs before anything scatters into the same buffer. That is
    // what lets the caller leave it uninitialized.
    if !(narrow
        && ffn.gate.lora.is_none()
        && ffn.up.lora.is_none()
        && crate::gpu_transformer::spark_fp8::backward_pair(
            gpu.context,
            &cache.weights.all(),
            &input.all(),
            &grad_gate_up.all(),
            [None, peak.as_ref()],
            grad_input,
            &mut [device_of_mut(&mut ffn.gate)?, device_of_mut(&mut ffn.up)?],
            rows,
            0.0,
        )?)
    {
        gpu.linear_packed_backward_input(
            &cache.weights.all(),
            2 * width,
            inner,
            &grad_gate_up.all(),
            narrow,
            false,
            grad_input,
            rows,
            0.0,
        )?;
        gpu.accumulate_packed_projection_grad(
            &mut [&mut ffn.gate, &mut ffn.up],
            &grad_gate_up.all(),
            &input.all(),
            narrow,
            rows,
        )?;
    }
    Ok(())
}

/// MoE backward.
///
/// Everything is one launch or one GEMM per expert over the whole batch: the
/// gate gradients are a row-wise dot product, the expert gradients run on the
/// same grouped buffers the forward pass built, and the router's top-k
/// renormalization, softmax, load-balancing loss and z-loss are three kernels
/// over `[rows, num_experts]`.
#[allow(clippy::too_many_arguments)]
fn backward_moe(
    gpu: &Gpu<'_>,
    moe: &mut MoeLayer,
    cache: &MoeGpuCache,
    input: &Act,
    grad_output: &CudaSlice<f32>,
    grad_input: &mut CudaSlice<f32>,
    valid_tokens: usize,
    (pooled_counts, pooled_tokens): &(Vec<usize>, usize),
    rows: usize,
) -> Result<(), NetworkError> {
    let experts = moe.config.num_experts;
    let top_k = moe.config.experts_per_token;
    let d_model = moe.d_model();
    let width = moe.config.d_ff;
    let routed = cache.routed;

    if let (Some(shared), Some(shared_cache)) = (moe.shared.as_mut(), &cache.shared) {
        // The norm's backward pass leaves no operand copy for a routed layer,
        // whose router and gathers read the FP32 gradient; it is made here.
        let upstream = gpu.narrowed(&grad_output.slice(..), rows * d_model, input.is_narrow())?;
        backward_swiglu(
            gpu,
            shared,
            shared_cache,
            input,
            &upstream,
            grad_input,
            rows,
        )?;
    }

    let mut grad_gates = gpu.zeros(rows * top_k)?;
    if routed > 0 {
        unsafe {
            gpu.context
                .stream
                .launch_builder(&gpu.context.model.row_dot)
                .arg(&mut grad_gates)
                .arg(&cache.slot_of)
                .arg(grad_output)
                .arg(&cache.token_of)
                .arg(&cache.output)
                .arg(&(routed as i32))
                .arg(&(d_model as i32))
                .launch(warp_per_row_grid(routed))
                .map_err(cuda_err("gate gradient kernel"))?;
        }

        let narrow = cache.input.is_narrow();
        let mut grad_expert_output = gpu.act(routed * d_model, narrow)?;
        gpu.gather_scaled(
            &mut grad_expert_output,
            &grad_output.slice(..),
            false,
            &cache.token_of,
            &cache.gates,
            true,
            routed,
            d_model,
        )?;

        let down = cache.expert.down.as_ref().ok_or_else(|| {
            NetworkError::Cuda("the routed feed-forward cache has no down projection".into())
        })?;
        let down_stride = d_model * width;
        let grouped = grouped_experts(gpu, moe, narrow, routed, &[&cache.expert.weights, down]);
        let (counts, offsets) = (&cache.counts, &cache.offsets);
        let mut grad_hidden = if grouped {
            let stream = &gpu.context.stream;
            let (w, _w) = down.bytes.device_ptr(stream);
            let (g, _g) = grad_expert_output.bytes.device_ptr(stream);
            grouped_widened(gpu, routed * width, |c| {
                expert_problems(counts, offsets, |expert, offset, count| GroupedProblem {
                    transa: cublasOperation_t::CUBLAS_OP_N,
                    transb: cublasOperation_t::CUBLAS_OP_N,
                    m: width,
                    n: count,
                    k: d_model,
                    a: w + bf16_bytes(expert * down_stride),
                    lda: width,
                    b: g + bf16_bytes(offset * d_model),
                    ldb: d_model,
                    c: c + bf16_bytes(offset * width),
                    ldc: width,
                })
            })?
        } else {
            gpu.uninit(routed * width)?
        };
        // The weight gradients stay one GEMM per expert. cuBLAS's
        // grouped entry point only takes BF16 results, and a BF16 gradient
        // would round every step's update; a tile-list kernel with FP32
        // accumulation into each expert's gradient would group them too.
        for (expert, module) in moe.experts.iter_mut().enumerate() {
            let count = cache.counts[expert];
            if count == 0 {
                continue;
            }
            let offset = cache.offsets[expert];
            let upstream = grad_expert_output.at(offset * d_model);
            if !grouped {
                let mut grad = grad_hidden.slice_mut(offset * width..);
                gpu.linear_packed_backward_input(
                    &down.at(expert * down_stride),
                    d_model,
                    width,
                    &upstream,
                    narrow,
                    false,
                    &mut grad,
                    count,
                    0.0,
                )?;
            }
            gpu.accumulate_projection_grad(
                &mut module.down,
                &upstream,
                &cache.expert.hidden.at(offset * width),
                narrow,
                count,
            )?;
        }

        let GateUp::Full(gate_up) = &cache.expert.gate_up else {
            return Err(NetworkError::Cuda(
                "routed SwiGLU expects FP32 gates".into(),
            ));
        };
        let grad_gate_up = gpu.swiglu_backward(gate_up, &grad_hidden, routed, width, narrow)?;

        let packed_stride = 2 * width * d_model;
        let mut grad_expert_input = if grouped {
            let stream = &gpu.context.stream;
            let (w, _w) = cache.expert.weights.bytes.device_ptr(stream);
            let (g, _g) = grad_gate_up.bytes.device_ptr(stream);
            grouped_widened(gpu, routed * d_model, |c| {
                expert_problems(counts, offsets, |expert, offset, count| GroupedProblem {
                    transa: cublasOperation_t::CUBLAS_OP_N,
                    transb: cublasOperation_t::CUBLAS_OP_N,
                    m: d_model,
                    n: count,
                    k: 2 * width,
                    a: w + bf16_bytes(expert * packed_stride),
                    lda: d_model,
                    b: g + bf16_bytes(offset * 2 * width),
                    ldb: 2 * width,
                    c: c + bf16_bytes(offset * d_model),
                    ldc: d_model,
                })
            })?
        } else {
            gpu.uninit(routed * d_model)?
        };
        for (expert, module) in moe.experts.iter_mut().enumerate() {
            let count = cache.counts[expert];
            if count == 0 {
                continue;
            }
            let offset = cache.offsets[expert];
            let rows_in = cache.input.at(offset * d_model);
            let upstream = grad_gate_up.at(offset * 2 * width);
            let weights = cache.expert.weights.at(expert * packed_stride);
            if !grouped {
                let mut grad = grad_expert_input.slice_mut(offset * d_model..);
                gpu.linear_packed_backward_input(
                    &weights,
                    2 * width,
                    d_model,
                    &upstream,
                    narrow,
                    false,
                    &mut grad,
                    count,
                    0.0,
                )?;
            }
            gpu.accumulate_packed_projection_grad(
                &mut [&mut module.gate, &mut module.up],
                &upstream,
                &rows_in,
                narrow,
                count,
            )?;
        }

        gpu.scatter(
            grad_input,
            &grad_expert_input,
            &cache.token_of,
            routed,
            d_model,
        )?;
    }

    // Gate gradients flow back through the top-k renormalization, then through
    // the softmax. The load-balancing loss adds a term on the probabilities;
    // the z-loss acts on the logits directly.
    let mut grad_probabilities = gpu.zeros(rows * experts)?;
    unsafe {
        gpu.context
            .stream
            .launch_builder(&gpu.context.model.grad_probabilities)
            .arg(&mut grad_probabilities)
            .arg(&grad_gates)
            .arg(&cache.probabilities)
            .arg(&cache.expert_of)
            .arg(&(rows as i32))
            .arg(&(experts as i32))
            .arg(&(top_k as i32))
            .launch(cfg(rows))
            .map_err(cuda_err("router gate gradient kernel"))?;
    }

    // The balance loss reads the load pooled over the passes, so its
    // gradient does too.
    let pooled_tokens = *pooled_tokens;
    if moe.config.aux_loss_weight != 0.0 && pooled_tokens > 0 {
        let slots = (pooled_tokens * top_k) as f32;
        let loads: Vec<f32> = pooled_counts
            .iter()
            .map(|&count| count as f32 / slots)
            .collect();
        let loads = gpu.upload(&loads)?;
        let scale = moe.config.aux_loss_weight * experts as f32 / pooled_tokens as f32;
        unsafe {
            gpu.context
                .stream
                .launch_builder(&gpu.context.model.aux_grad)
                .arg(&mut grad_probabilities)
                .arg(&loads)
                .arg(&cache.expert_of)
                .arg(&(rows as i32))
                .arg(&(experts as i32))
                .arg(&(top_k as i32))
                .arg(&scale)
                .launch(cfg(rows * experts))
                .map_err(cuda_err("load-balancing gradient kernel"))?;
        }
    }

    let z_factor = if moe.config.router_z_loss_weight != 0.0 {
        2.0 * moe.config.router_z_loss_weight / valid_tokens.max(1) as f32
    } else {
        0.0
    };
    let mut grad_logits = gpu.zeros(rows * experts)?;
    unsafe {
        gpu.context
            .stream
            .launch_builder(&gpu.context.model.grad_logits)
            .arg(&mut grad_logits)
            .arg(&grad_probabilities)
            .arg(&cache.probabilities)
            .arg(&cache.log_sum_exp)
            .arg(&cache.expert_of)
            .arg(&(rows as i32))
            .arg(&(experts as i32))
            .arg(&(top_k as i32))
            .arg(&z_factor)
            .launch(cfg(rows))
            .map_err(cuda_err("router logit gradient kernel"))?;
    }

    gpu.linear_backward_input(
        device_of(moe.router.pass(cache.pass))?,
        &grad_logits,
        grad_input,
        rows,
        1.0,
    )?;
    let grad_logits = gpu.narrowed(&grad_logits.slice(..), rows * experts, input.is_narrow())?;
    gpu.accumulate_projection_grad(
        moe.router.pass_mut(cache.pass),
        &grad_logits.all(),
        &input.all(),
        input.is_narrow(),
        rows,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_training::cuda_doctor;
    use crate::norm::RmsNorm;

    /// Same contract as the other CUDA tests: no device means the parity tests
    /// report success without running, a broken device is a failure.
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

    #[test]
    fn packed_grad_strides_and_accumulation_or_skip_without_device() {
        let Some(_) = cuda_or_skip() else { return };
        let context = GpuContext::with_precision(0, true).unwrap();
        let gpu = Gpu { context: &context };
        let (rows, cols) = (32, 512);
        let mut a = Matrix::from_vec(512, cols, vec![0.; 512 * cols]);
        let mut b = Matrix::from_vec(256, cols, vec![0.; 256 * cols]);
        let mut first = DeviceParam::new(context.clone(), &a, false).unwrap();
        let mut second = DeviceParam::new(context.clone(), &b, false).unwrap();
        let x = gpu.upload(&vec![1.; rows * cols]).unwrap();
        let x = gpu.narrowed(&x.slice(..), rows * cols, true).unwrap();
        let dy: Vec<_> = (0..rows * 768)
            .map(|i| if i % 768 < 512 { 2. } else { -3. })
            .collect();
        let grad = gpu.upload(&dy).unwrap();
        let grad = gpu.narrowed(&grad.slice(..), dy.len(), true).unwrap();
        for step in 1..=2 {
            // Reset just one parameter. Each output must select its own beta.
            first.zero_grad();
            gpu.accumulate_packed_grad(
                &mut [&mut first, &mut second],
                &grad.all(),
                &x.all(),
                true,
                rows,
            )
            .unwrap();
            first.download_grad(&mut a).unwrap();
            second.download_grad(&mut b).unwrap();
            assert!(a.data.iter().all(|&x| x == 64.));
            assert!(b.data.iter().all(|&x| x == -96. * step as f32));
        }
    }

    fn ramp(len: usize) -> Vec<f32> {
        ramp_from(len, 0)
    }

    /// A second, differently phased ramp, so an operand and its upstream
    /// gradient are not the same numbers.
    fn ramp_from(len: usize, offset: usize) -> Vec<f32> {
        (0..len)
            .map(|i| (((i + offset) * 37) % 23) as f32 / 11.0 - 1.0)
            .collect()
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

    #[test]
    fn an_allocation_that_cannot_fit_says_out_of_memory_rather_than_cuda() {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        let gpu = Gpu { context: &context };
        // Four tebibytes: larger than any card, so the driver refuses it
        // without disturbing whatever else is resident.
        match gpu.zeros(1 << 40) {
            Err(NetworkError::CudaOutOfMemory {
                requested_mib,
                free_mib,
            }) => {
                assert_eq!(requested_mib, 4 * 1024 * 1024);
                assert!(free_mib > 0, "a working device reports some free memory");
            }
            other => panic!("expected an out-of-memory error, got {other:?}"),
        }
    }

    #[test]
    fn wide_rmsnorm_accumulates_ragged_rows_and_copies_the_residual() {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        let gpu = Gpu { context: &context };
        let (rows, cols) = (1025, 1280);
        let x = gpu.upload(&vec![1.0; rows * cols]).unwrap();
        let inv = gpu.upload(&vec![1.0; rows]).unwrap();
        let weight = gpu.upload(&vec![1.0; cols]).unwrap();
        let mut dw = gpu.upload(&vec![2.0; cols]).unwrap();
        let (dx, operand) = gpu
            .rmsnorm_backward(
                &x,
                &x,
                &weight,
                &inv,
                &mut dw.slice_mut(..),
                &x,
                true,
                Some(false),
                rows,
                cols,
            )
            .unwrap();
        assert!(
            gpu.download(&dw)
                .unwrap()
                .iter()
                .all(|&x| x == rows as f32 + 2.0)
        );
        assert!(gpu.download(&dx).unwrap().iter().all(|&x| x == 1.0));
        assert!(
            gpu.download_act(&operand.unwrap())
                .unwrap()
                .iter()
                .all(|&x| x == 1.0)
        );
    }

    #[test]
    fn the_rmsnorm_kernels_match_the_host_or_skip_without_device() {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        let gpu = Gpu { context: &context };
        for (rows, cols) in [(5, 8), (5, 1280)] {
            let mut norm = RmsNorm::new(cols, 1e-6);
            norm.weight.value.data = ramp(cols).iter().map(|v| 1.0 + v * 0.25).collect();
            let input = Matrix::from_vec(rows, cols, ramp(rows * cols));
            let grad_output = Matrix::from_vec(rows, cols, ramp_from(rows * cols, 3));

            let weight = gpu.upload(&norm.weight.value.data).unwrap();
            let device_input = gpu.upload(&input.data).unwrap();
            let (output, inverse, _) = gpu
                .rmsnorm(
                    &device_input,
                    &weight.as_view(),
                    rows,
                    cols,
                    norm.eps,
                    false,
                    false,
                )
                .unwrap();
            assert_close(
                "rmsnorm forward",
                &gpu.download_act(&output).unwrap(),
                &norm.forward(&input).data,
                1e-5,
            );

            let device_grad = gpu.upload(&grad_output.data).unwrap();
            let mut grad_weight = gpu.zeros(cols).unwrap();
            let grad_input = gpu
                .rmsnorm_backward(
                    &device_input,
                    &device_grad,
                    &weight,
                    &inverse,
                    &mut grad_weight.slice_mut(..),
                    &device_grad,
                    false,
                    None,
                    rows,
                    cols,
                )
                .unwrap()
                .0;

            let host_grad_input = norm.backward(&input, &grad_output);
            assert_close(
                "rmsnorm grad_input",
                &gpu.download(&grad_input).unwrap(),
                &host_grad_input.data,
                1e-5,
            );
            assert_close(
                "rmsnorm grad_weight",
                &gpu.download(&grad_weight).unwrap(),
                &norm.weight.grad.data,
                1e-5,
            );
        }
    }

    #[test]
    fn the_rope_kernel_matches_the_host_or_skips_without_device() {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        let gpu = Gpu { context: &context };
        let (sequences, seq_len, heads, head_dim) = (2, 3, 2, 4);
        let rows = sequences * seq_len;
        let width = heads * head_dim;

        let rope = Rope::new(head_dim, 16, 10_000.0).unwrap();
        let tables = gpu.rope_tables(&rope).unwrap();
        // The kernel rotates in place in whichever precision the buffer holds,
        // so both layouts run here; BF16 keeps eight mantissa bits, hence the
        // wider tolerance.
        for (narrow, tolerance) in [(false, 1e-5), (true, 1e-2)] {
            let mut host = Matrix::from_vec(rows, width, ramp(rows * width));
            let wide = gpu.upload(&host.data).unwrap();
            let mut device = gpu.narrowed(&wide.slice(..), rows * width, narrow).unwrap();

            gpu.rope(
                &mut device,
                &tables,
                rows,
                heads,
                head_dim,
                seq_len,
                1.0,
                width,
                0,
            )
            .unwrap();
            rope.apply_batched(&mut host, heads, seq_len).unwrap();
            assert_close(
                "rope",
                &gpu.download_act(&device).unwrap(),
                &host.data,
                tolerance,
            );

            // The inverse is the same kernel with the opposite sign, which is
            // what the backward pass uses.
            gpu.rope(
                &mut device,
                &tables,
                rows,
                heads,
                head_dim,
                seq_len,
                -1.0,
                width,
                0,
            )
            .unwrap();
            rope.apply_inverse_batched(&mut host, heads, seq_len)
                .unwrap();
            assert_close(
                "rope inverse",
                &gpu.download_act(&device).unwrap(),
                &host.data,
                tolerance,
            );
        }
    }

    #[test]
    fn the_causal_probability_kernels_mask_and_normalize_or_skip_without_device() {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        let gpu = Gpu { context: &context };
        let (sequences, seq_len) = (2, 4);
        let rows = sequences * seq_len;

        let scores = ramp(rows * seq_len);
        // The fused forward pass leaves exactly this statistic behind.
        let log_sum_exp: Vec<f32> = (0..rows)
            .map(|row| {
                let source = &scores[row * seq_len..row * seq_len + row % seq_len + 1];
                let max = source.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                max + source.iter().map(|v| (v - max).exp()).sum::<f32>().ln()
            })
            .collect();
        let mut device = gpu.upload(&scores).unwrap();
        let device_lse = gpu.upload(&log_sum_exp).unwrap();
        gpu.probs_from_lse(&mut device, &device_lse, rows, seq_len, true)
            .unwrap();
        let probabilities = gpu.download(&device).unwrap();

        for row in 0..rows {
            let visible = row % seq_len + 1;
            let slice = &probabilities[row * seq_len..(row + 1) * seq_len];

            let mut expected = vec![0.0f32; seq_len];
            let source = &scores[row * seq_len..row * seq_len + visible];
            let max = source.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let total: f32 = source.iter().map(|v| (v - max).exp()).sum();
            for (slot, &value) in expected.iter_mut().zip(source) {
                *slot = (value - max).exp() / total;
            }

            assert_close(
                &format!("causal probabilities row {row}"),
                slice,
                &expected,
                1e-6,
            );
            // Everything past the diagonal is masked, not merely small.
            assert!(slice[visible..].iter().all(|&p| p == 0.0));
        }

        // The backward pass of a softmax whose upstream gradient is constant is
        // zero, which is a check the masking cannot pass by accident.
        let mut grad = gpu.upload(&vec![1.0; rows * seq_len]).unwrap();
        gpu.softmax_backward(&mut grad, &device, rows, seq_len, true)
            .unwrap();
        assert_close(
            "causal softmax backward",
            &gpu.download(&grad).unwrap(),
            &vec![0.0; rows * seq_len],
            1e-6,
        );
    }

    #[test]
    fn compact_swiglu_peaks_follow_the_rounded_operands() {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        let gpu = Gpu { context: &context };
        // The last block is partial and the two derivative bands have
        // different magnitudes. Include negative maxima and an all-zero row.
        let rows = 7;
        for width in [3968, 3840, 4608, 5120] {
            let n = rows * width;
            let mut gu = vec![bf16::from_f32(0.); 2 * n];
            let mut up = vec![bf16::from_f32(0.); n];
            for (i, value) in up.iter_mut().enumerate().skip(width) {
                let j = i + i / width * width;
                gu[j] = bf16::from_f32((i % 59) as f32 / 12. - 2.);
                gu[j + width] = bf16::from_f32((i % 107) as f32 / 13. - 5.);
                *value = bf16::from_f32((i % 11) as f32 / 7. - 1.);
            }
            gu[2 * n - width - 1] = bf16::from_f32(2.);
            gu[2 * n - 1] = bf16::from_f32(-16.);
            up[n - 1] = bf16::from_f32(5.);
            let g = context.stream.clone_htod(&gu).unwrap();
            let grad = context.stream.clone_htod(&up).unwrap();
            for p in [None, Some(&grad)] {
                let expected = if let Some(d) = p {
                    gpu.swiglu_backward(&g, d, rows, width, true).unwrap()
                } else {
                    gpu.swiglu(&g, rows, width, true).unwrap()
                };
                let (out, peak) = gpu.swiglu_peak(&g, p, rows).unwrap();
                let rounded = gpu.download_act(&expected).unwrap();
                assert_eq!(rounded, gpu.download_act(&out).unwrap());
                let maximum = rounded
                    .iter()
                    .map(|x| x.abs().to_bits() >> 16)
                    .max()
                    .unwrap();
                assert_eq!(context.stream.clone_dtoh(&peak).unwrap(), [maximum]);
            }
        }
    }

    #[test]
    fn compact_swiglu_matches_widened_operands_in_both_directions() {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        let gpu = Gpu { context: &context };
        // Both the vector path and an odd-width row with a scalar tail.
        for (rows, width) in [(7, 3968), (5, 13)] {
            let operands = |count, seed| {
                let rounded: Vec<_> = ramp_from(count, seed)
                    .into_iter()
                    .map(bf16::from_f32)
                    .collect();
                let wide = rounded.iter().map(|x| x.to_f32()).collect::<Vec<_>>();
                (
                    context.stream.clone_htod(&rounded).unwrap(),
                    gpu.upload(&wide).unwrap(),
                )
            };
            let (g, wg) = operands(rows * width * 2, 9);
            let (up, wup) = operands(rows * width, 4);
            let check = |x: Act, y: Act| {
                let x = gpu.download_act(&x).unwrap();
                let y = gpu.download_act(&y).unwrap();
                assert!(x.iter().all(|v| v.is_finite()));
                assert_eq!(x, y);
            };
            check(
                gpu.swiglu(&g, rows, width, true).unwrap(),
                gpu.swiglu(&wg, rows, width, true).unwrap(),
            );
            check(
                gpu.swiglu_backward(&g, &up, rows, width, true).unwrap(),
                gpu.swiglu_backward(&wg, &wup, rows, width, true).unwrap(),
            );
        }
    }

    #[test]
    fn the_swiglu_kernel_matches_the_host_formula_or_skips_without_device() {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        let gpu = Gpu { context: &context };
        let (rows, width) = (4, 4);
        let len = rows * width;

        let gate = ramp(len);
        let up = ramp_from(len, 5);
        // Gate and up interleave by row, which is the layout the fused
        // projection produces.
        let mut fused = Vec::with_capacity(2 * len);
        for row in 0..rows {
            fused.extend_from_slice(&gate[row * width..(row + 1) * width]);
            fused.extend_from_slice(&up[row * width..(row + 1) * width]);
        }
        let gate_up = gpu.upload(&fused).unwrap();
        let hidden = gpu.swiglu(&gate_up, rows, width, false).unwrap();

        let silu = |x: f32| x / (1.0 + (-x).exp());
        let expected: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| silu(g) * u).collect();
        assert_close(
            "swiglu",
            &gpu.download_act(&hidden).unwrap(),
            &expected,
            1e-6,
        );

        let grad_hidden = gpu.upload(&vec![1.0; len]).unwrap();
        let grad_fused = gpu
            .swiglu_backward(&gate_up, &grad_hidden, rows, width, false)
            .unwrap();
        let grad_fused = gpu.download_act(&grad_fused).unwrap();
        let mut grad_gate = Vec::with_capacity(len);
        let mut grad_up = Vec::with_capacity(len);
        for row in 0..rows {
            let base = row * 2 * width;
            grad_gate.extend_from_slice(&grad_fused[base..base + width]);
            grad_up.extend_from_slice(&grad_fused[base + width..base + 2 * width]);
        }

        // Compared against a central difference of the same formula.
        let epsilon = 1e-3;
        let numeric: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| (silu(g + epsilon) * u - silu(g - epsilon) * u) / (2.0 * epsilon))
            .collect();
        assert_close("swiglu grad_gate", &grad_gate, &numeric, 2e-3);
        assert_close(
            "swiglu grad_up",
            &grad_up,
            &gate.iter().map(|&g| silu(g)).collect::<Vec<_>>(),
            1e-6,
        );
    }

    #[test]
    fn the_router_kernels_select_and_renormalize_or_skip_without_device() {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        let gpu = Gpu { context: &context };
        let (rows, experts, top_k) = (4, 5, 2);

        let logits = ramp(rows * experts);
        let device_logits = gpu.upload(&logits).unwrap();
        let mut probabilities = gpu.zeros(rows * experts).unwrap();
        let mut log_sum_exp = gpu.zeros(rows).unwrap();
        unsafe {
            gpu.context
                .stream
                .launch_builder(&gpu.context.model.softmax_lse)
                .arg(&mut probabilities)
                .arg(&mut log_sum_exp)
                .arg(&device_logits)
                .arg(&(rows as i32))
                .arg(&(experts as i32))
                .launch(cfg(rows))
                .unwrap();
        }

        // The last row is padding, which must be routed nowhere.
        let flags: Vec<i32> = (0..rows).map(|row| i32::from(row + 1 < rows)).collect();
        let valid = gpu.upload_flags(&flags).unwrap();
        let mut expert_of = gpu.context.stream.alloc_zeros::<i32>(rows * top_k).unwrap();
        let mut gate_of = gpu.zeros(rows * top_k).unwrap();
        unsafe {
            gpu.context
                .stream
                .launch_builder(&gpu.context.model.topk_gate)
                .arg(&mut expert_of)
                .arg(&mut gate_of)
                .arg(&probabilities)
                .arg(&valid)
                .arg(&(rows as i32))
                .arg(&(experts as i32))
                .arg(&(top_k as i32))
                .launch(cfg(rows))
                .unwrap();
        }

        let probabilities = gpu.download(&probabilities).unwrap();
        let log_sum_exp = gpu.download(&log_sum_exp).unwrap();
        let assigned = gpu.download_signed(&expert_of).unwrap();
        let gates = gpu.download(&gate_of).unwrap();

        for row in 0..rows {
            let slice = &probabilities[row * experts..(row + 1) * experts];
            let sum: f32 = slice.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "row {row} softmax sums to {sum}");

            let source = &logits[row * experts..(row + 1) * experts];
            let max = source.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let expected = max + source.iter().map(|v| (v - max).exp()).sum::<f32>().ln();
            assert!((log_sum_exp[row] - expected).abs() < 1e-5);

            let selected = &assigned[row * top_k..(row + 1) * top_k];
            if row + 1 == rows {
                assert!(selected.iter().all(|&expert| expert < 0), "padding routed");
                assert!(
                    gates[row * top_k..(row + 1) * top_k]
                        .iter()
                        .all(|&g| g == 0.0)
                );
                continue;
            }

            // The selected experts are the top-k, and their gates renormalize.
            let mut order: Vec<usize> = (0..experts).collect();
            order.sort_by(|&a, &b| slice[b].total_cmp(&slice[a]));
            assert_eq!(
                selected.iter().map(|&e| e as usize).collect::<Vec<_>>(),
                order[..top_k],
                "row {row} top-{top_k}"
            );
            let total: f32 = selected.iter().map(|&e| slice[e as usize]).sum();
            for (rank, &expert) in selected.iter().enumerate() {
                let expected = slice[expert as usize] / total;
                assert!((gates[row * top_k + rank] - expected).abs() < 1e-6);
            }
        }
    }

    /// The shape of one attention layer, so the host reference and the device
    /// path under test are described once instead of by eleven loose arguments.
    #[derive(Clone, Copy)]
    struct AttentionShape {
        sequences: usize,
        seq_len: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        scale: f32,
    }

    /// A plain quadratic reference for causal grouped-query attention. Returns
    /// the merged output and the probability matrix laid out the way the
    /// backward GEMMs read it, `[head][sequence][query, key]`.
    fn host_attention(
        queries: &[f32],
        keys: &[f32],
        values: &[f32],
        shape: AttentionShape,
    ) -> (Vec<f32>, Vec<f32>) {
        let AttentionShape {
            sequences,
            seq_len,
            heads,
            kv_heads,
            head_dim,
            scale,
        } = shape;
        let (group, query_width, kv_width) =
            (heads / kv_heads, heads * head_dim, kv_heads * head_dim);
        let mut out = vec![0.0; queries.len()];
        let mut probabilities = vec![0.0; heads * sequences * seq_len * seq_len];
        for s in 0..sequences {
            for h in 0..heads {
                let kv = h / group;
                for i in 0..seq_len {
                    let q = ((s * seq_len + i) * query_width) + h * head_dim;
                    let mut row = vec![0.0f32; i + 1];
                    for (j, p) in row.iter_mut().enumerate() {
                        let k = ((s * seq_len + j) * kv_width) + kv * head_dim;
                        *p = (0..head_dim)
                            .map(|d| queries[q + d] * keys[k + d])
                            .sum::<f32>()
                            * scale;
                    }
                    let top = row.iter().cloned().fold(f32::MIN, f32::max);
                    let total: f32 = row.iter().map(|p| (p - top).exp()).sum();
                    let base = ((h * sequences + s) * seq_len + i) * seq_len;
                    for (j, p) in row.iter().enumerate() {
                        let weight = (p - top).exp() / total;
                        probabilities[base + j] = weight;
                        let v = ((s * seq_len + j) * kv_width) + kv * head_dim;
                        for d in 0..head_dim {
                            out[q + d] += weight * values[v + d];
                        }
                    }
                }
            }
        }
        (out, probabilities)
    }

    #[test]
    fn the_attention_forward_matches_the_host_or_skips_without_device() {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        let gpu = Gpu { context: &context };
        let shape = AttentionShape {
            sequences: 2,
            seq_len: 11,
            heads: 4,
            kv_heads: 2,
            head_dim: 8,
            scale: 1.0 / 8.0f32.sqrt(),
        };
        let rows = shape.sequences * shape.seq_len;
        let wiggle = |len: usize, offset: usize| -> Vec<f32> {
            (0..len)
                .map(|i| ((i + offset) as f32 * 0.37).sin() * 0.8)
                .collect()
        };
        let queries = wiggle(rows * shape.heads * shape.head_dim, 0);
        let keys = wiggle(rows * shape.kv_heads * shape.head_dim, 5);
        let values = wiggle(rows * shape.kv_heads * shape.head_dim, 11);
        let (host_out, host_probabilities) = host_attention(&queries, &keys, &values, shape);

        let device_queries = gpu.upload(&queries).unwrap();
        let device_keys = gpu.upload(&keys).unwrap();
        let device_values = gpu.upload(&values).unwrap();

        let (group, block_size) = (shape.heads / shape.kv_heads, shape.seq_len * shape.seq_len);
        let (query_width, kv_width) = (
            shape.heads * shape.head_dim,
            shape.kv_heads * shape.head_dim,
        );
        let scores_of = |probabilities: &mut CudaSlice<f32>| {
            for head in 0..shape.heads {
                let query = device_queries.slice(head * shape.head_dim..);
                let key = device_keys.slice((head / group) * shape.head_dim..);
                let mut scores = probabilities.slice_mut(head * shape.sequences * block_size..);
                gemm_rhs_transposed_batched(
                    gpu.context,
                    &query,
                    query_width,
                    &key,
                    kv_width,
                    &mut scores,
                    shape.seq_len,
                    shape.seq_len,
                    shape.seq_len,
                    shape.head_dim,
                    shape.scale,
                    0.0,
                    shape.sequences,
                    shape.seq_len * query_width,
                    shape.seq_len * kv_width,
                    block_size,
                )
                .unwrap();
            }
        };

        let mut probabilities = gpu
            .zeros(shape.heads * shape.sequences * block_size)
            .unwrap();
        scores_of(&mut probabilities);
        let mut lse = gpu.zeros(shape.heads * rows).unwrap();
        gpu.softmax_lse(
            &mut probabilities,
            &mut lse,
            shape.heads * shape.sequences * shape.seq_len,
            shape.seq_len,
            true,
        )
        .unwrap();
        assert_close(
            "causal softmax probabilities",
            &gpu.download(&probabilities).unwrap(),
            &host_probabilities,
            2e-6,
        );

        let mut merged = gpu.zeros(queries.len()).unwrap();
        for head in 0..shape.heads {
            let head_probabilities = probabilities.slice(head * shape.sequences * block_size..);
            let value = device_values.slice((head / group) * shape.head_dim..);
            let mut head_merged = merged.slice_mut(head * shape.head_dim..);
            gemm_plain_batched(
                gpu.context,
                &head_probabilities,
                shape.seq_len,
                &value,
                kv_width,
                &mut head_merged,
                query_width,
                shape.seq_len,
                shape.head_dim,
                shape.seq_len,
                1.0,
                0.0,
                shape.sequences,
                block_size,
                shape.seq_len * kv_width,
                shape.seq_len * query_width,
            )
            .unwrap();
        }
        assert_close(
            "attention forward",
            &gpu.download(&merged).unwrap(),
            &host_out,
            2e-5,
        );

        // The backward pass throws the probabilities away and rebuilds them
        // from the scores and the log-sum-exp, so the rebuild has to reproduce
        // the same softmax.
        scores_of(&mut probabilities);
        gpu.probs_from_lse(
            &mut probabilities,
            &lse,
            shape.heads * shape.sequences * shape.seq_len,
            shape.seq_len,
            true,
        )
        .unwrap();
        assert_close(
            "probabilities rebuilt from the log-sum-exp",
            &gpu.download(&probabilities).unwrap(),
            &host_probabilities,
            2e-6,
        );
    }

    /// The device's FP8 widening against the host's, bit for bit in FP32,
    /// on a random matrix with rows of very different size (so the scales
    /// spread and some weights land on subnormal codes), a zero row and a
    /// row offset, then one projection through it against the host product.
    #[test]
    fn an_fp8_weight_widens_to_the_host_bits_or_skips_without_device() {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        let gpu = Gpu { context: &context };
        let (units, inner) = (41, 300);
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut values: Vec<f32> = (0..units * inner)
            .map(|i| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1442695040888963407);
                let u = (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                // Row r spans 2^(r - 20), and a heavy tail inside every row.
                u * u * u * 8.0 * 2.0f32.powi((i / inner) as i32 - 20)
            })
            .collect();
        values[7 * inner..8 * inner].fill(0.0);
        let host =
            crate::quantized::Quantized::from_matrix_fp8(&Matrix::from_vec(units, inner, values));
        let (bytes, scales) = host.parts_fp8().unwrap();
        assert!(
            bytes.iter().any(|b| b & 0x78 == 0 && b & 7 != 0),
            "no subnormal codes"
        );
        let weights = gpu.fp8(bytes, scales, units, inner).unwrap();
        let want = host.dequantize();
        for first in [0, 5] {
            let wide = gpu
                .widened_fp8(&weights, first, units - first, inner, false)
                .unwrap();
            let got = gpu.download_act(&wide).unwrap();
            let want = &want.data[first * inner..];
            assert_eq!(got.len(), want.len());
            for (i, (g, w)) in got.iter().zip(want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "weight {i} from row {first}: {g:e} vs {w:e}"
                );
            }
        }

        let rows = 6;
        let input = ramp_from(rows * inner, 3);
        let mut x = gpu.act(rows * inner, true).unwrap();
        gpu.cast_into(
            &mut x.bytes.slice_mut(..),
            &gpu.upload(&input).unwrap().slice(..),
            rows * inner,
            true,
        )
        .unwrap();
        let x_host = Matrix::from_vec(rows, inner, gpu.download_act(&x).unwrap());
        let mut out = gpu.upload(&vec![0.0; rows * units]).unwrap();
        gpu.project(
            &weights,
            units,
            inner,
            &x.all(),
            true,
            &mut out.slice_mut(..),
            rows,
            0.0,
        )
        .unwrap();
        let got = gpu.download(&out).unwrap();
        let expected = host.matmul_rhs_transposed(&x_host);
        for (unit, scale) in scales.iter().enumerate() {
            for row in 0..rows {
                let (g, w) = (got[row * units + unit], expected.data[row * units + unit]);
                // BF16 rounding of the widened weight, 2^-9 of each term.
                let bound =
                    scale * 448.0 * x_host.row(row).iter().map(|v| v.abs()).sum::<f32>() / 256.0;
                assert!(
                    (g - w).abs() <= bound + 1e-30,
                    "row {row} unit {unit}: {g:e} vs {w:e}"
                );
            }
        }
    }

    /// `rows x inner` values whose rows span 2^-20 to 2^20 with a heavy tail
    /// inside each (subnormal E4M3 codes), row 2 zero when there is one.
    fn fp8_values(rows: usize, inner: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        let mut values: Vec<f32> = (0..rows * inner)
            .map(|i| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1442695040888963407);
                let u = (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                u * u * u * 8.0 * 2.0f32.powi(((i / inner) % 41) as i32 - 20)
            })
            .collect();
        if rows > 2 {
            values[2 * inner..3 * inner].fill(0.0);
        }
        values
    }

    /// `values` as a device operand, BF16 when `narrow`, and the host copy of
    /// what the device holds.
    fn fp8_operand(gpu: &Gpu<'_>, values: &[f32], rows: usize, narrow: bool) -> (Act, Matrix) {
        let mut x = gpu.act(values.len(), narrow).unwrap();
        gpu.cast_into(
            &mut x.bytes.slice_mut(..),
            &gpu.upload(values).unwrap().slice(..),
            values.len(),
            narrow,
        )
        .unwrap();
        let host = Matrix::from_vec(rows, values.len() / rows, gpu.download_act(&x).unwrap());
        (x, host)
    }

    /// The FP8 GEMM's activation quantizer against the host encoder, bit for
    /// bit, from FP32 and BF16 input. No FP8 instruction, so the 3060 runs it.
    #[test]
    fn e4m3_row_quantization_matches_the_host_or_skips_without_device() {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        let gpu = Gpu { context: &context };
        for (rows, inner) in [(43, 300), (1, 1), (5, 4097)] {
            for narrow in [false, true] {
                let values = fp8_values(rows, inner, 0x9e37_79b9_7f4a_7c15);
                let (x, host) = fp8_operand(&gpu, &values, rows, narrow);
                let (q, scales) = gpu
                    .quantized_e4m3_rows(&x.all(), narrow, rows, inner)
                    .unwrap();
                let want = crate::quantized::Quantized::from_matrix_fp8(&host);
                let (want_q, want_scales) = want.parts_fp8().unwrap();
                let got_q = context.stream.clone_dtoh(&q).unwrap();
                let got_scales = gpu.download(&scales).unwrap();
                assert_eq!(
                    &got_q[..rows * inner],
                    want_q,
                    "{rows}x{inner} narrow {narrow}"
                );
                let bits = |v: &[f32]| v.iter().map(|s| s.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&got_scales), bits(want_scales));
            }
        }
    }

    /// The sm_89+ FP8 GEMM against its host math
    /// (`Quantized::matmul_fp8_activations`, gate rel_l2 < 1e-3) and the FP32
    /// product of the unquantized operands (reported, loose gate), on ragged
    /// shapes, FP32 and BF16 input and `beta` 0 and 1. UNVERIFIED: it skips on
    /// the 3060 (sm_86) and no sm_89 or sm_120 card has run it yet.
    #[test]
    #[ignore = "needs sm_89+"]
    fn the_fp8_gemm_matches_the_host_reference_on_sm_89_or_skips() {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        let device = context.stream.context();
        let (major, minor) = device.compute_capability().unwrap();
        let Some(gemm) = crate::cuda_fp8::load(device) else {
            eprintln!("skipped: needs sm_89+, device 0 is {major}.{minor}");
            return;
        };
        let gpu = Gpu { context: &context };
        let rel_l2 = |got: &[f32], want: &[f32]| {
            let (mut diff, mut norm) = (0.0f64, 0.0f64);
            for (g, w) in got.iter().zip(want) {
                diff += f64::from(g - w).powi(2);
                norm += f64::from(*w).powi(2);
            }
            (diff / norm.max(1e-300)).sqrt()
        };
        // (rows, units, inner, first): whole tiles, ragged edges on all three
        // axes, an inner that is not a multiple of 16 or 32, a weight row
        // offset, and one row.
        for (rows, units, inner, first) in [
            (64, 64, 64, 0),
            (130, 77, 300, 0),
            (1, 200, 3072, 0),
            (257, 129, 33, 3),
            (7, 3072, 96, 0),
            (100, 70, 4097, 0),
        ] {
            let w = fp8_values(first + units, inner, 0x2545_f491_4f6c_dd1d);
            let w = Matrix::from_vec(first + units, inner, w);
            let host_w = crate::quantized::Quantized::from_matrix_fp8(&w);
            let (bytes, scales) = host_w.parts_fp8().unwrap();
            let weights = gpu.fp8(bytes, scales, first + units, inner).unwrap();
            let unit_rows = Matrix::from_vec(units, inner, w.data[first * inner..].to_vec());
            let host_w = crate::quantized::Quantized::from_matrix_fp8(&unit_rows);
            for (narrow, beta) in [(true, 0.0), (false, 1.0)] {
                let values: Vec<f32> = ramp_from(rows * inner, 7)
                    .iter()
                    .enumerate()
                    .map(|(i, v)| v * (1.0 + (i / inner) as f32))
                    .collect();
                let (x, x_host) = fp8_operand(&gpu, &values, rows, narrow);
                let start = ramp_from(rows * units, 2);
                let mut out = gpu.upload(&start).unwrap();
                gpu.project_fp8_mma(
                    &gemm,
                    &weights,
                    first,
                    units,
                    inner,
                    &x.all(),
                    narrow,
                    &mut out.slice_mut(..),
                    rows,
                    beta,
                )
                .unwrap();
                let got = gpu.download(&out).unwrap();
                context.stream.synchronize().unwrap();
                let timer = std::time::Instant::now();
                for _ in 0..50 {
                    gpu.project_fp8_mma(
                        &gemm,
                        &weights,
                        first,
                        units,
                        inner,
                        &x.all(),
                        narrow,
                        &mut out.slice_mut(..),
                        rows,
                        beta,
                    )
                    .unwrap();
                }
                context.stream.synchronize().unwrap();
                eprintln!(
                    "sm={major}.{minor} rows={rows} units={units} inner={inner} narrow={narrow} fp8_project_us={:.2}",
                    timer.elapsed().as_secs_f64() * 2e4
                );
                let mut reference = host_w.matmul_fp8_activations(&x_host);
                let mut exact = Matrix::new(rows, units);
                x_host.dot_rhs_transposed(&unit_rows, &mut exact);
                for (i, s) in start.iter().enumerate() {
                    reference.data[i] += beta * s;
                    exact.data[i] += beta * s;
                }
                let (to_host, to_f32) = (rel_l2(&got, &reference.data), rel_l2(&got, &exact.data));
                eprintln!(
                    "{rows}x{units}x{inner} first {first} narrow {narrow} beta {beta}: \
                     rel_l2 {to_host:.3e} to the host FP8 math, {to_f32:.3e} to FP32"
                );
                assert!(to_host < 1e-3, "against the host FP8 math: {to_host:e}");
                assert!(to_f32 < 0.1, "against FP32: {to_f32:e}");
            }
        }
    }

    /// Every int8 GEMV the decode step can pick - one row, the four-row
    /// kernel's row groups, both of the tensor-core kernel's sequence tiles -
    /// against the host product on the device's own int8 bytes. 37 units leave
    /// a partial 16-unit tile.
    #[test]
    fn an_int8_projection_matches_the_host_for_every_batch_or_skips_without_device() {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        let gpu = Gpu { context: &context };
        // 288 is nine steps of 32 over the tensor-core kernel's eight warps, so
        // every warp adds a partial sum and one wraps round; 48 takes the
        // warp-per-unit kernel.
        for (units, inner) in [(37, 288), (37, 48)] {
            let weights = gpu.upload(&ramp(units * inner)).unwrap();
            let packed = gpu.quantized(&weights.slice(..), units, inner).unwrap();
            let bytes = context.stream.clone_dtoh(&packed.all()).unwrap();
            let scales = gpu.download(packed.scales.as_ref().unwrap()).unwrap();
            for rows in [1, 4, 6, 8, 9, 16] {
                for beta in [0.0, 0.5] {
                    let input = gpu.upload(&ramp_from(rows * inner, 5)).unwrap();
                    let mut x = gpu.act(rows * inner, true).unwrap();
                    gpu.cast_into(
                        &mut x.bytes.slice_mut(..),
                        &input.slice(..),
                        rows * inner,
                        true,
                    )
                    .unwrap();
                    let x_host = gpu.download_act(&x).unwrap();
                    let start = ramp_from(rows * units, 9);
                    let mut out = gpu.upload(&start).unwrap();
                    gpu.project(
                        &packed,
                        units,
                        inner,
                        &x.all(),
                        true,
                        &mut out.slice_mut(..),
                        rows,
                        beta,
                    )
                    .unwrap();
                    let expected: Vec<f32> = (0..rows * units)
                        .map(|i| {
                            let (row, unit) = (i / units, i % units);
                            let dot: f32 = (0..inner)
                                .map(|k| {
                                    x_host[row * inner + k]
                                        * f32::from(bytes[unit * inner + k] as i8)
                                })
                                .sum();
                            dot * scales[unit] + beta * start[i]
                        })
                        .collect();
                    assert_close(
                        &format!("{inner} wide, {rows} rows, beta {beta}"),
                        &gpu.download(&out).unwrap(),
                        &expected,
                        1e-4,
                    );
                }
            }
        }
    }

    /// A small model whose layers mix as `kinds`, FP32, two chunks a sequence.
    /// MLA layers get head width 32, so mixed precision runs the fused kernels.
    fn gated_delta_model(kinds: &[crate::mixer::MixerKind]) -> crate::TransformerLm {
        gated_delta_builder(kinds).build().unwrap()
    }

    fn gated_delta_builder(
        kinds: &[crate::mixer::MixerKind],
    ) -> crate::transformer::TransformerBuilder {
        crate::TransformerLm::builder()
            .vocab_size(24)
            .d_model(16)
            .n_layers(kinds.len())
            .heads(4, 2, 4)
            .d_ff(32)
            .moe_layers(Vec::<usize>::new())
            .max_seq_len(32)
            .mixers(kinds.iter().copied())
            .mla(crate::mla::MlaConfig::new(2, 16, 16, 32, 8))
            .gated_delta(crate::gated_delta::GatedDeltaConfig {
                n_heads: 2,
                key_dim: 4,
                value_dim: 6,
                gate_rank: 3,
                chunk: 4,
                ..crate::gated_delta::GatedDeltaConfig::default()
            })
            .optimizer(crate::optimizers::Optimizer::adam(1e-2))
            .seed(1234)
            .mixed_precision(false)
    }

    fn train_step_matches_the_host(kinds: &[crate::mixer::MixerKind]) {
        model_train_step_matches_the_host(gated_delta_model(kinds));
    }

    /// Two train steps on a ragged batch, then every weight against the host.
    fn model_train_step_matches_the_host(mut cpu: crate::TransformerLm) {
        if cuda_or_skip().is_none() {
            return;
        }
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        let batch = [
            vec![3u32, 8, 1, 5, 2, 7, 9],
            vec![9, 4, 4, 0, 11, 6, 2],
            vec![2, 6, 1],
        ];
        for step in 0..2 {
            let host = cpu.train_step(&batch).unwrap();
            let device = gpu.train_step(&batch).unwrap();
            assert!(
                (host.lm_loss - device.lm_loss).abs() < 1e-3,
                "step {step}: loss {} on the device vs {} on the host",
                device.lm_loss,
                host.lm_loss
            );
            assert!(
                (host.mtp_loss - device.mtp_loss).abs() < 1e-3
                    && (host.auxiliary_loss - device.auxiliary_loss).abs() < 1e-3,
                "step {step}: MTP loss {} on the device vs {} on the host",
                device.mtp_loss,
                host.mtp_loss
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
                1e-3,
            );
        }
    }

    /// A MoE block in the loop routes each pass with its own router and
    /// balances the load pooled over the passes; another one sits outside.
    fn looped_moe_model() -> crate::TransformerLm {
        crate::TransformerLm::builder()
            .vocab_size(24)
            .d_model(16)
            .n_layers(4)
            .heads(4, 2, 4)
            .d_ff(32)
            .moe_d_ff(12)
            .experts(4, 2)
            .moe_layers([1, 3])
            .shared_expert(true)
            .aux_loss_weight(0.5)
            .looping(crate::LoopConfig {
                start: 1,
                len: 2,
                count: 3,
            })
            .max_seq_len(32)
            .optimizer(crate::optimizers::Optimizer::adam(1e-2))
            .seed(1234)
            .mixed_precision(false)
            .build()
            .unwrap()
    }

    #[test]
    fn a_looped_moe_train_step_on_the_device_matches_the_host_or_skips_without_device() {
        model_train_step_matches_the_host(looped_moe_model());
    }

    #[test]
    fn a_looped_moe_decoder_on_the_device_matches_the_host_or_skips_without_device() {
        decode_model_matches_the_host(looped_moe_model());
    }

    #[test]
    fn a_gated_delta_train_step_on_the_device_matches_the_host_or_skips_without_device() {
        use crate::mixer::MixerKind;
        train_step_matches_the_host(&[MixerKind::GatedDelta, MixerKind::GatedDelta]);
    }

    #[test]
    fn a_hybrid_train_step_on_the_device_matches_the_host_or_skips_without_device() {
        use crate::mixer::MixerKind;
        train_step_matches_the_host(&[MixerKind::Attention, MixerKind::GatedDelta]);
    }

    /// BF16 activations around the FP32 Gated DeltaNet kernels: over a few
    /// train steps the loss tracks the host within 2%, and the first
    /// gradient norm within 15%. The toy layer's gradients are that touchy
    /// (four-wide heads through an L2 norm): rounding only the host's
    /// embedding to BF16 moves the hybrid's norm by 2.3%, against 0.07%
    /// without the Gated DeltaNet layer. The 500-step curve in
    /// `examples/bf16_loss_check.rs` is the real check.
    fn mixed_precision_step_tracks_the_host(kinds: &[crate::mixer::MixerKind]) {
        if cuda_or_skip().is_none() {
            return;
        }
        let mut cpu = gated_delta_model(kinds);
        cpu.set_mixed_precision(true);
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        let batch = crate::batch::TokenBatch::new(&[
            vec![3u32, 8, 1, 5, 2, 7, 9],
            vec![9, 4, 4, 0, 11, 6, 2],
        ])
        .unwrap();
        cpu.zero_grad();
        gpu.zero_grad();
        cpu.accumulate_step(&batch).unwrap();
        gpu.accumulate_step(&batch).unwrap();
        let (host, device) = (cpu.grad_norm().unwrap(), gpu.grad_norm().unwrap());
        // 15% because the toy layer's gradient moves 2.3% from
        // rounding the embedding alone; tighten with a wider model if this
        // ever hides a real BF16 regression.
        assert!(
            (device - host).abs() <= 0.15 * host,
            "{kinds:?} BF16 gradient norm: {device} on the device vs {host} on the host"
        );
        let sequences = [vec![3u32, 8, 1, 5, 2, 7, 9], vec![9, 4, 4, 0, 11, 6, 2]];
        for step in 0..3 {
            let (host, device) = (
                cpu.train_step(&sequences).unwrap().lm_loss,
                gpu.train_step(&sequences).unwrap().lm_loss,
            );
            assert!(
                (host - device).abs() <= 2e-2 * host,
                "{kinds:?} step {step} BF16 loss: {device} on the device vs {host} on the host"
            );
        }
    }

    #[test]
    fn a_gated_delta_mixed_precision_step_tracks_the_host_or_skips_without_device() {
        use crate::mixer::MixerKind;
        mixed_precision_step_tracks_the_host(&[MixerKind::GatedDelta, MixerKind::GatedDelta]);
        mixed_precision_step_tracks_the_host(&[
            MixerKind::GatedDelta,
            MixerKind::Mla,
            MixerKind::Attention,
        ]);
    }

    #[test]
    fn a_checkpointed_hybrid_step_matches_an_unchecked_one_or_skips_without_device() {
        use crate::mixer::MixerKind;
        if cuda_or_skip().is_none() {
            return;
        }
        let kinds = [MixerKind::GatedDelta, MixerKind::Mla, MixerKind::Attention];
        let mut plain = gated_delta_model(&kinds);
        let mut checked = gated_delta_builder(&kinds)
            .checkpoint(0..3)
            .build()
            .unwrap();
        plain.to_cuda(0, 8192).unwrap();
        checked.to_cuda(0, 8192).unwrap();
        let batch = [
            vec![3u32, 8, 1, 5, 2, 7, 9],
            vec![9, 4, 4, 0, 11, 6, 2],
            vec![2, 6, 1],
        ];
        for step in 0..2 {
            let (a, b) = (
                plain.train_step(&batch).unwrap(),
                checked.train_step(&batch).unwrap(),
            );
            assert!(
                (a.lm_loss - b.lm_loss).abs() < 1e-5,
                "step {step}: loss {} checkpointed vs {}",
                b.lm_loss,
                a.lm_loss
            );
        }
        plain.sync_from_device().unwrap();
        checked.sync_from_device().unwrap();
        for (index, (a, b)) in plain
            .params_mut()
            .iter()
            .zip(checked.params_mut())
            .enumerate()
        {
            assert_close(
                &format!("parameter {index}"),
                &b.value.data,
                &a.value.data,
                1e-5,
            );
        }
    }

    /// 200 steps of the Kaze-mini-3 shape on the device, under the default
    /// `ExitedRows::Visible` and then `Hidden` (both with `GateForm::Plain`):
    /// the loss falls, no value goes non-finite, and after training the depth
    /// thresholds route half the tokens into pass 2 and a quarter into pass 3
    /// (within 0.05). Ignored by default: about 65 s a form, and its 2 GiB of
    /// device memory makes the memory-peak tests that run beside it fail. Run
    /// it with `--ignored kaze_mini_3 --nocapture`.
    #[test]
    #[ignore]
    fn kaze_mini_3_trains_on_the_device_or_skips_without_device() {
        if cuda_doctor(0, 8192).is_err() {
            return;
        }
        for exited in [crate::ExitedRows::Visible, crate::ExitedRows::Hidden] {
            kaze_mini_3_trains(exited);
        }
    }

    fn kaze_mini_3_trains(exited: crate::ExitedRows) {
        use crate::mixer::MixerKind::{Attention as W, GatedDelta as G, Mla as M};
        let started = std::time::Instant::now();
        let mut model = crate::TransformerLm::builder()
            .vocab_size(49_152)
            .d_model(512)
            .n_layers(10)
            .mixers([G, W, M, G, W, G, W, M, G, M])
            .gated_delta(crate::gated_delta::GatedDeltaConfig::default())
            .mla(crate::MlaConfig::new(8, 64, 64, 128, 256))
            .heads(8, 2, 64)
            .attention_window(Some(512))
            .d_ff(2048)
            .moe_d_ff(416)
            .experts(16, 4)
            .moe_layers([3, 4, 5, 6])
            .shared_expert(true)
            .max_seq_len(512)
            .looping(crate::LoopConfig {
                start: 3,
                len: 4,
                count: 3,
            })
            .mor(crate::MorConfig {
                shares: vec![0.5, 0.5],
                threshold_momentum: 0.99,
                aux_weight: 0.0,
                alpha: 0.1,
                exited,
                gate: crate::GateForm::Plain,
            })
            .ngram_memory(crate::NgramMemoryConfig {
                orders: vec![2, 3],
                heads: 4,
                rows: 390_625,
                width: 16,
                pad_id: 0,
                seed: 7,
                fuse_before: vec![1, 3],
            })
            .seed(7)
            .build()
            .unwrap();
        println!(
            "kaze-mini-3 parameter_counts: {:?}",
            model.parameter_counts()
        );
        let mut memory = crate::NgramMemory::new(
            model.config.ngram_memory.clone().unwrap(),
            model.config.vocab_size,
        )
        .unwrap();
        model.to_cuda(0, 8192).unwrap();

        // A learnable stream: an affine walk over 512 ids with rare jumps.
        let mut seed = 12345u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        let mut batch = || {
            let streams: Vec<Vec<u32>> = (0..8)
                .map(|_| {
                    let mut id = next() % 512;
                    (0..256)
                        .map(|_| {
                            id = if next() % 16 == 0 {
                                next() % 512
                            } else {
                                (id * 5 + 3) % 512
                            };
                            id + 1
                        })
                        .collect()
                })
                .collect();
            let slices: Vec<&[u32]> = streams.iter().map(Vec::as_slice).collect();
            TokenBatch::new(&slices).unwrap()
        };
        let mut losses = Vec::new();
        let mut rows = Vec::new();
        for step in 0..200 {
            let batch = batch();
            let mut gathered = Matrix::new(0, 0);
            memory.rows_for_batch(&batch, &mut rows);
            memory.gather(&rows, &mut gathered);
            model.zero_grad();
            let (loss, grad_memory) = model.accumulate_step_memory(&batch, &gathered).unwrap();
            assert!(
                loss.lm_loss.is_finite() && loss.auxiliary_loss.is_finite(),
                "step {step}"
            );
            assert!(
                grad_memory.data.iter().all(|g| g.is_finite()),
                "step {step}"
            );
            memory.accumulate(&rows, &grad_memory).unwrap();
            model.step(1.0);
            memory.step(5e-3).unwrap();
            losses.push(loss.lm_loss);
            if step % 20 == 0 || step == 199 {
                println!("kaze-mini-3 step {step}: loss {:.4}", loss.lm_loss);
            }
        }

        // Shares over four fresh batches, so one batch's noise does not decide.
        let (mut taken, mut tokens) = (vec![0usize; 3], 0);
        for _ in 0..4 {
            let batch = batch();
            let mut gathered = Matrix::new(0, 0);
            memory.rows_for_batch(&batch, &mut rows);
            memory.gather(&rows, &mut gathered);
            let (logits, cache) = model.forward_batch_memory(&batch, &gathered).unwrap();
            assert!(logits.data.iter().all(|v| v.is_finite()));
            tokens += batch.batch() * batch.seq_len();
            for (sum, active) in taken.iter_mut().zip(cache.depth_active()) {
                *sum += active.iter().filter(|&&a| a).count();
            }
        }
        let shares: Vec<f32> = taken.iter().map(|&n| n as f32 / tokens as f32).collect();
        let head = losses[..10].iter().sum::<f32>() / 10.0;
        let tail = losses[190..].iter().sum::<f32>() / 10.0;
        println!(
            "kaze-mini-3 {exited:?}: loss {head:.4} -> {tail:.4}, shares {shares:?}, thresholds {:?}, {:.1?}",
            model.depth_thresholds(),
            started.elapsed()
        );
        assert!(tail < head - 1.0, "{exited:?}: loss {head} -> {tail}");
        assert_eq!(shares.len(), 3);
        assert!(
            (shares[1] - 0.5).abs() < 0.05,
            "{exited:?}: share_2 {}",
            shares[1]
        );
        assert!(
            (shares[2] - 0.25).abs() < 0.05,
            "{exited:?}: share_3 {}",
            shares[2]
        );
    }

    /// The depth-routing model of the host tests: a Gated DeltaNet and a
    /// window block, a loop of the same pair with a MoE feed-forward in its
    /// window block run three times, then a coda pair.
    fn routed_builder() -> crate::transformer::TransformerBuilder {
        routed_builder_with(crate::ExitedRows::Hidden, crate::GateForm::Plain)
    }

    fn routed_builder_with(
        exited: crate::ExitedRows,
        gate: crate::GateForm,
    ) -> crate::transformer::TransformerBuilder {
        use crate::mixer::MixerKind::{Attention as A, GatedDelta as G};
        gated_delta_builder(&[G, A, G, A, G, A])
            .d_model(32)
            .heads(4, 2, 8)
            .moe_d_ff(12)
            .experts(4, 2)
            .moe_layers([3])
            .shared_expert(true)
            .attention_window(Some(4))
            .looping(crate::LoopConfig {
                start: 2,
                len: 2,
                count: 3,
            })
            .mor(crate::MorConfig {
                shares: vec![0.5, 0.5],
                threshold_momentum: 0.99,
                aux_weight: 0.0,
                alpha: 0.1,
                exited,
                gate,
            })
    }

    #[test]
    fn memory_gate_matches_host_at_the_clamp_and_on_both_sides() {
        let Some(context) = cuda_or_skip() else {
            return;
        };
        let gpu = Gpu { context: &context };
        let scores = [
            -16., -1., -1.01e-6, -1.0e-6, -1.0e-9, 0., 1.0e-9, 1.0e-6, 1.01e-6, 1., 16.,
        ];
        let n = scores.len();
        let ones = gpu.upload(&vec![1.0; n]).unwrap();
        let x = gpu.upload(&scores).unwrap();
        let mut slopes = gpu.uninit(n).unwrap();
        let mut gates = gpu.uninit(n).unwrap();
        let mut out = gpu.uninit(n).unwrap();
        let dy = gpu.upload(&vec![-0.25; n]).unwrap();
        let mut gv = gpu.uninit(n).unwrap();
        let mut dx = gpu.uninit(n).unwrap();
        let mut dk = gpu.uninit(n).unwrap();
        unsafe {
            context
                .stream
                .launch_builder(&context.model.memory_gate)
                .arg(&mut out)
                .arg(&mut gates)
                .arg(&mut slopes)
                .arg(&ones)
                .arg(&ones)
                .arg(&x)
                .arg(&ones)
                .arg(&(n as i32))
                .arg(&1i32)
                .arg(&1f32)
                .launch(warp_per_row_grid(n))
                .unwrap();
            context
                .stream
                .launch_builder(&context.model.memory_gate_backward)
                .arg(&mut gv)
                .arg(&mut dx)
                .arg(&mut dk)
                .arg(&dy)
                .arg(&ones)
                .arg(&x)
                .arg(&ones)
                .arg(&gates)
                .arg(&slopes)
                .arg(&(n as i32))
                .arg(&1i32)
                .arg(&1f32)
                .launch(warp_per_row_grid(n))
                .unwrap();
        }
        let got = gpu.download(&gates).unwrap();
        let grad = gpu.download(&dx).unwrap();
        for (i, score) in scores.into_iter().enumerate() {
            let gate = crate::ngram_memory::gate(score);
            let want = -0.25 * crate::ngram_memory::gate_slope(score, gate);
            assert!((got[i] - gate).abs() <= 2e-7);
            assert!((grad[i] - want).abs() <= 3e-7 * want.abs());
        }
    }

    fn memory_config(fuse_before: Vec<usize>) -> crate::NgramMemoryConfig {
        crate::NgramMemoryConfig {
            orders: vec![2, 3],
            heads: 2,
            rows: 200,
            width: 3,
            pad_id: 0,
            seed: 11,
            fuse_before,
        }
    }

    const ROUTED_BATCH: [&[u32]; 3] = [
        &[3, 8, 1, 5, 2, 7, 9, 4, 11, 6],
        &[9, 4, 4, 0, 11, 6, 2, 1, 7, 7],
        &[2, 6, 1, 13, 5],
    ];

    /// The memory rows of `batch`, or none for a model without a memory.
    fn memory_of(model: &crate::TransformerLm, batch: &TokenBatch) -> Option<Matrix> {
        let config = model.config.ngram_memory.clone()?;
        let memory = crate::NgramMemory::new(config, model.embedding.vocab_size()).unwrap();
        let (mut rows, mut out) = (Vec::new(), Matrix::new(0, 0));
        memory.rows_for_batch(batch, &mut rows);
        memory.gather(&rows, &mut out);
        Some(out)
    }

    fn accumulate(model: &mut crate::TransformerLm, batch: &TokenBatch) -> (f32, f32, Matrix) {
        model.zero_grad();
        let (loss, grad_memory) = match memory_of(model, batch) {
            Some(memory) => model.accumulate_step_memory(batch, &memory).unwrap(),
            None => (model.accumulate_step(batch).unwrap(), Matrix::new(0, 0)),
        };
        (loss.lm_loss, loss.auxiliary_loss, grad_memory)
    }

    /// One accumulated step on the host and on the device: the losses, the
    /// gradient norm and `dL/dmemory` agree, then two Adam steps leave every
    /// weight where the host's are.
    fn routed_step_matches_the_host(mut cpu: crate::TransformerLm, tolerance: f32) {
        if cuda_or_skip().is_none() {
            return;
        }
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        let batch = TokenBatch::new(&ROUTED_BATCH).unwrap();
        for step in 0..2 {
            let (host_loss, host_aux, host_memory) = accumulate(&mut cpu, &batch);
            let (device_loss, device_aux, device_memory) = accumulate(&mut gpu, &batch);
            assert!(
                (host_loss - device_loss).abs() <= tolerance * host_loss
                    && (host_aux - device_aux).abs() <= tolerance * host_aux.abs().max(1.0),
                "step {step}: loss {device_loss} (aux {device_aux}) on the device vs \
                 {host_loss} (aux {host_aux}) on the host"
            );
            let (host, device) = (cpu.grad_norm().unwrap(), gpu.grad_norm().unwrap());
            assert!(
                (host - device).abs() <= 10.0 * tolerance * host,
                "step {step}: gradient norm {device} on the device vs {host} on the host"
            );
            assert_close(
                "dL/dmemory",
                &device_memory.data,
                &host_memory.data,
                10.0 * tolerance,
            );
            assert_close(
                "depth thresholds",
                gpu.depth_thresholds(),
                cpu.depth_thresholds(),
                10.0 * tolerance,
            );
            cpu.step(1.0);
            gpu.step(1.0);
        }
        gpu.sync_from_device().unwrap();
        for (index, (device_param, host_param)) in
            gpu.params_mut().iter().zip(cpu.params_mut()).enumerate()
        {
            assert_close(
                &format!("parameter {index}"),
                &device_param.value.data,
                &host_param.value.data,
                10.0 * tolerance,
            );
        }
    }

    #[test]
    fn a_routed_step_on_the_device_matches_the_host_or_skips_without_device() {
        routed_step_matches_the_host(routed_builder().build().unwrap(), 1e-4);
    }

    /// MLA as the first loop block: holes and padding masked under Hidden,
    /// read-only rows' latent keys from their frozen stream under Visible.
    #[test]
    fn a_routed_mla_step_on_the_device_matches_the_host_or_skips_without_device() {
        use crate::mixer::MixerKind::{Attention as A, GatedDelta as G, Mla as M};
        for exited in [crate::ExitedRows::Hidden, crate::ExitedRows::Visible] {
            let model = routed_builder_with(exited, crate::GateForm::Plain)
                .mixers([G, A, M, A, G, A])
                .mla(crate::mla::MlaConfig::new(2, 4, 4, 8, 6))
                .ngram_memory(memory_config(vec![1, 2]))
                .build()
                .unwrap();
            routed_step_matches_the_host(model, 1e-3);
        }
    }

    #[test]
    fn a_routed_memory_step_on_the_device_matches_the_host_or_skips_without_device() {
        let model = routed_builder()
            .ngram_memory(memory_config(vec![1, 2]))
            .build()
            .unwrap();
        routed_step_matches_the_host(model, 1e-4);
        // A memory without depth routing fuses at every loop pass.
        use crate::mixer::MixerKind::{Attention as A, GatedDelta as G};
        let model = gated_delta_builder(&[G, A, G, A])
            .looping(crate::LoopConfig {
                start: 1,
                len: 2,
                count: 2,
            })
            .ngram_memory(memory_config(vec![0, 1]))
            .build()
            .unwrap();
        routed_step_matches_the_host(model, 1e-4);
    }

    /// Read-only exited rows and the threshold-shifted gate train on the
    /// device as on the host, in FP32, checkpointed and in BF16.
    #[test]
    fn visible_routed_steps_on_the_device_match_the_host_or_skip_without_device() {
        if cuda_or_skip().is_none() {
            return;
        }
        for gate in [crate::GateForm::Plain, crate::GateForm::AboveThreshold] {
            let builder = || {
                routed_builder_with(crate::ExitedRows::Visible, gate)
                    .ngram_memory(memory_config(vec![1, 2]))
            };
            // Step-0 gradients agree to 3e-8, but the optimizer step moves one
            // loop-block matrix 2.6e-4 apart, so the parameters drift past 1e-3.
            routed_step_matches_the_host(builder().build().unwrap(), 1e-3);
            routed_step_matches_the_host(builder().checkpoint(0..6).build().unwrap(), 1e-3);
            let mut cpu = builder().build().unwrap();
            cpu.set_mixed_precision(true);
            let mut gpu = cpu.clone();
            gpu.to_cuda(0, 8192).unwrap();
            let batch = TokenBatch::new(&ROUTED_BATCH).unwrap();
            for step in 0..3 {
                let (host, _, _) = accumulate(&mut cpu, &batch);
                let (device, _, _) = accumulate(&mut gpu, &batch);
                assert!(
                    (host - device).abs() <= 2e-2 * host && device.is_finite(),
                    "{gate:?} step {step} BF16 loss: {device} on the device vs {host} on the host"
                );
                cpu.step(1.0);
                gpu.step(1.0);
            }
        }
    }

    /// BF16 activations: the routed model's losses within 2% of the host's.
    /// A token whose gate sits at the threshold may route differently, so
    /// the weights are not compared.
    #[test]
    fn a_routed_mixed_precision_step_tracks_the_host_or_skips_without_device() {
        if cuda_or_skip().is_none() {
            return;
        }
        let mut cpu = routed_builder()
            .ngram_memory(memory_config(vec![1, 2]))
            .build()
            .unwrap();
        cpu.set_mixed_precision(true);
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        let batch = TokenBatch::new(&ROUTED_BATCH).unwrap();
        for step in 0..3 {
            let (host, _, _) = accumulate(&mut cpu, &batch);
            let (device, _, _) = accumulate(&mut gpu, &batch);
            assert!(
                (host - device).abs() <= 2e-2 * host && device.is_finite(),
                "step {step} BF16 loss: {device} on the device vs {host} on the host"
            );
            cpu.step(1.0);
            gpu.step(1.0);
        }
    }

    #[test]
    fn a_checkpointed_routed_step_matches_an_unchecked_one_or_skips_without_device() {
        if cuda_or_skip().is_none() {
            return;
        }
        let build = |checkpoint: bool| {
            let builder = routed_builder().ngram_memory(memory_config(vec![1, 2]));
            let builder = if checkpoint {
                builder.checkpoint(0..6)
            } else {
                builder
            };
            let mut model = builder.build().unwrap();
            model.to_cuda(0, 8192).unwrap();
            model
        };
        let (mut plain, mut checked) = (build(false), build(true));
        let batch = TokenBatch::new(&ROUTED_BATCH).unwrap();
        for step in 0..2 {
            let (a, _, grad_a) = accumulate(&mut plain, &batch);
            let (b, _, grad_b) = accumulate(&mut checked, &batch);
            assert!((a - b).abs() < 1e-5, "step {step}: loss {b} vs {a}");
            assert_close("dL/dmemory", &grad_b.data, &grad_a.data, 1e-5);
            plain.step(1.0);
            checked.step(1.0);
        }
        plain.sync_from_device().unwrap();
        checked.sync_from_device().unwrap();
        for (index, (a, b)) in plain
            .params_mut()
            .iter()
            .zip(checked.params_mut())
            .enumerate()
        {
            assert_close(
                &format!("parameter {index}"),
                &b.value.data,
                &a.value.data,
                1e-5,
            );
        }
    }

    /// The looped MoE model with its blocks checkpointed: a pass's
    /// recompute reads the router matrix of its own loop pass.
    #[test]
    fn a_checkpointed_looped_moe_train_step_on_the_device_matches_the_host_or_skips_without_device()
    {
        let mut model = looped_moe_model();
        model.set_checkpoint(0..4);
        model_train_step_matches_the_host(model);
    }

    #[test]
    fn an_mla_train_step_on_the_device_matches_the_host_or_skips_without_device() {
        use crate::mixer::MixerKind;
        train_step_matches_the_host(&[MixerKind::Mla, MixerKind::Mla]);

        // BF16 activations: the loss and the gradient norm track the host.
        if cuda_or_skip().is_none() {
            return;
        }
        let mut cpu = gated_delta_model(&[MixerKind::Mla, MixerKind::Attention]);
        cpu.set_mixed_precision(true);
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        let batch = crate::batch::TokenBatch::new(&[
            vec![3u32, 8, 1, 5, 2, 7, 9],
            vec![9, 4, 4, 0, 11, 6, 2],
        ])
        .unwrap();
        cpu.zero_grad();
        gpu.zero_grad();
        let host = cpu.accumulate_step(&batch).unwrap();
        let device = gpu.accumulate_step(&batch).unwrap();
        assert!(
            (host.lm_loss - device.lm_loss).abs() <= 2e-2 * host.lm_loss,
            "BF16 loss: {} on the device vs {} on the host",
            device.lm_loss,
            host.lm_loss
        );
        let (host, device) = (cpu.grad_norm().unwrap(), gpu.grad_norm().unwrap());
        assert!(
            (device - host).abs() <= 2e-2 * host,
            "BF16 gradient norm: {device} on the device vs {host} on the host"
        );
    }

    #[test]
    fn a_gated_delta_mla_attention_train_step_on_the_device_matches_the_host_or_skips_without_device()
     {
        use crate::mixer::MixerKind;
        train_step_matches_the_host(&[MixerKind::GatedDelta, MixerKind::Mla, MixerKind::Attention]);
    }

    #[test]
    fn a_windowed_train_step_on_the_device_matches_the_host_or_skips_without_device() {
        use crate::mixer::MixerKind;
        // FP32, so the three-kernel path, on a ragged batch: the window and
        // the padding mask in the forward and the backward pass.
        let kinds = [
            MixerKind::Attention,
            MixerKind::GatedDelta,
            MixerKind::Attention,
        ];
        model_train_step_matches_the_host(
            gated_delta_builder(&kinds)
                .attention_window(Some(3))
                .build()
                .unwrap(),
        );
    }

    /// A BF16 model the fused kernels run, window `window`, `mixed` off for
    /// the host reference.
    fn windowed_flash_model(window: Option<usize>, head_dim: usize) -> crate::TransformerLm {
        crate::TransformerLm::builder()
            .vocab_size(32)
            .d_model(128)
            .n_layers(2)
            .heads(2, 1, head_dim)
            .d_ff(64)
            .moe_layers([0usize; 0])
            .max_seq_len(256)
            .optimizer(crate::optimizers::Optimizer::sgd(1.0))
            .seed(99)
            .mixed_precision(true)
            .attention_window(window)
            .build()
            .unwrap()
    }

    /// Two sequences, the second shorter so it is padded: longer than two
    /// 64-wide tiles, with a window that starts mid-tile, so the fused
    /// kernels skip whole tiles before the window, mask part of one, and mask
    /// padding keys and queries.
    fn windowed_batch() -> [Vec<u32>; 2] {
        let ids = |len: usize, step: usize| (0..len).map(|i| (i * step % 32) as u32).collect();
        [ids(150, 7), ids(90, 5)]
    }

    /// The largest gap between two logit matrices.
    fn max_gap(a: &crate::matrix::Matrix, b: &crate::matrix::Matrix) -> f32 {
        a.data
            .iter()
            .zip(&b.data)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    /// The fused kernels under a window and padding, forward and backward
    /// (one gradient-descent step at rate 1, then a forward pass), against
    /// the FP32 host and the device's three-kernel path, as the unmasked
    /// parity tests in `gpu_transformer` do. The plain-attention host run is
    /// the control: the window must move the logits far more than BF16 does.
    #[test]
    fn windowed_fused_attention_matches_the_host_or_skips_without_device() {
        if cuda_or_skip().is_none() {
            return;
        }
        let batch = windowed_batch();
        for head_dim in [64, 128] {
            let run = |window, device: bool, flash: bool, step: bool| {
                let mut model = windowed_flash_model(window, head_dim);
                if device {
                    model.to_cuda(0, 8192).unwrap();
                }
                crate::cuda_flash::OFF_ON_THIS_THREAD.set(!flash);
                let logits = (if step {
                    model.train_step(&batch).map(|_| ())
                } else {
                    Ok(())
                })
                .and_then(|()| model.forward_train(&batch).map(|(logits, _)| logits));
                crate::cuda_flash::OFF_ON_THIS_THREAD.set(false);
                logits.unwrap()
            };
            for step in [false, true] {
                let host = run(Some(70), false, true, step);
                let plain = run(None, false, true, step);
                let fused = run(Some(70), true, true, step);
                let split = run(Some(70), true, false, step);
                let (fused_error, split_error) = (max_gap(&fused, &host), max_gap(&split, &host));
                let label = format!("head {head_dim}, step {step}");
                assert!(
                    fused_error <= 2.0 * split_error.max(1e-3),
                    "{label}: the fused path is {fused_error} from the host where the three-kernel path is {split_error}"
                );
                let bound = if step { 0.1 } else { 1e-2 };
                assert!(
                    fused_error < bound,
                    "{label}: both device paths drifted: {fused_error}"
                );
                let window_gap = max_gap(&plain, &host);
                assert!(
                    window_gap > 4.0 * fused_error,
                    "{label}: the window moves the host logits by {window_gap}, the device is {fused_error} off"
                );
            }
        }
    }

    /// Windowed decoding over the fused prompt kernel and the decode kernel
    /// (BF16) and over the FP32 path, against the host's windowed cache.
    #[test]
    fn windowed_decode_matches_the_host_or_skips_without_device() {
        use crate::mixer::MixerKind;
        decode_model_matches_the_host(
            gated_delta_builder(&[MixerKind::Attention, MixerKind::GatedDelta])
                .attention_window(Some(3))
                .build()
                .unwrap(),
        );
        if cuda_or_skip().is_none() {
            return;
        }
        let cpu = windowed_flash_model(Some(70), 64);
        let plain = windowed_flash_model(None, 64);
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        // 150 positions: the decode grid skips one 64-position chunk before
        // the window. 240: it skips three, and the window, not a multiple of
        // the chunk, starts mid-chunk.
        let long: Vec<u32> = (0..240).map(|i| (i * 7 % 32) as u32).collect();
        for prompt in [windowed_batch()[0].clone(), long] {
            let (mut host, mut control, mut device) =
                (cpu.decoder(), plain.decoder(), gpu.decoder());
            host.feed(&prompt).unwrap();
            control.feed(&prompt).unwrap();
            device.feed(&prompt).unwrap();
            for step in 0..6 {
                let expected = host.logits().unwrap().to_vec();
                let actual = device.logits().unwrap();
                let gap = |a: &[f32], b: &[f32]| {
                    a.iter()
                        .zip(b)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max)
                };
                let (error, window_gap) = (
                    gap(actual, &expected),
                    gap(&expected, control.logits().unwrap()),
                );
                assert!(
                    error < 2e-2,
                    "{} positions, step {step}: the device is {error} from the host",
                    prompt.len()
                );
                assert!(
                    window_gap > 4.0 * error,
                    "step {step}: the window moves the logits by {window_gap}, the device is {error} off"
                );
                let id = (step as u32 * 5 + 3) % 32;
                host.push(id).unwrap();
                control.push(id).unwrap();
                device.push(id).unwrap();
            }
        }
    }

    /// A Gated DeltaNet and window-attention hybrid under mixed precision
    /// keeps BF16 keys and values, `kv_heads * head_dim` wide a position,
    /// and still decodes like the FP32 host.
    #[test]
    fn a_hybrid_keeps_its_window_cache_in_bf16_or_skips_without_device() {
        use crate::mixer::MixerKind;
        if cuda_or_skip().is_none() {
            return;
        }
        let build = |mixed: bool| {
            crate::TransformerLm::builder()
                .vocab_size(32)
                .d_model(128)
                .n_layers(2)
                .heads(2, 1, 64)
                .d_ff(64)
                .moe_layers([0usize; 0])
                .max_seq_len(256)
                .mixers([MixerKind::GatedDelta, MixerKind::Attention])
                .gated_delta(crate::gated_delta::GatedDeltaConfig {
                    n_heads: 2,
                    key_dim: 32,
                    value_dim: 32,
                    gate_rank: 8,
                    chunk: 16,
                    ..crate::gated_delta::GatedDeltaConfig::default()
                })
                .seed(99)
                .mixed_precision(mixed)
                .attention_window(Some(70))
                .build()
                .unwrap()
        };
        let cpu = build(false);
        let mut gpu = build(true);
        gpu.to_cuda(0, 8192).unwrap();
        let kv = DeviceKv::new(&gpu, gpu.device.as_ref().unwrap(), 1).unwrap();
        assert_eq!(kv.widths[1], 64, "BF16 keys and values, one KV head of 64");
        let prompt: Vec<u32> = (0..150).map(|i| (i * 7 % 32) as u32).collect();
        let (mut host, mut device) = (cpu.decoder(), gpu.decoder());
        host.feed(&prompt).unwrap();
        device.feed(&prompt).unwrap();
        for step in 0..4 {
            let expected = host.logits().unwrap().to_vec();
            let error = device
                .logits()
                .unwrap()
                .iter()
                .zip(&expected)
                .map(|(d, h)| (d - h).abs())
                .fold(0.0f32, f32::max);
            assert!(
                error < 2e-2,
                "step {step}: the device is {error} from the host"
            );
            let id = (step as u32 * 5 + 3) % 32;
            host.push(id).unwrap();
            device.push(id).unwrap();
        }
    }

    /// A two-layer window-attention model for the eviction tests.
    fn window_model(mixed: bool, window: usize) -> crate::TransformerLm {
        crate::TransformerLm::builder()
            .vocab_size(32)
            .d_model(128)
            .n_layers(2)
            .heads(2, 1, 64)
            .d_ff(64)
            .moe_layers([0usize; 0])
            .max_seq_len(128)
            .seed(41)
            .mixed_precision(mixed)
            .attention_window(Some(window))
            .build()
            .unwrap()
    }

    /// Device cached decode far past the window equals the batch forward,
    /// and each window cache's buffer stays a few windows long instead of
    /// growing with the context.
    #[test]
    fn a_device_window_cache_stays_bounded_or_skips_without_device() {
        if cuda_or_skip().is_none() {
            return;
        }
        let window = 5;
        let ids: Vec<u32> = (0..72).map(|i| (i * 7 % 32) as u32).collect();
        for mixed in [false, true] {
            let cpu = window_model(false, window);
            let (expected, _) = cpu.forward_train(&[&ids[..]]).unwrap();
            let mut gpu = window_model(mixed, window);
            gpu.to_cuda(0, 8192).unwrap();
            let context = gpu.device.clone().unwrap();
            let mut kv = DeviceKv::new(&gpu, &context, 1).unwrap();
            let prompt = 12;
            let mut at = 0;
            while at < ids.len() {
                let rows = if at == 0 { prompt } else { 1 };
                let logits = decode(
                    &gpu,
                    &context,
                    &ids[at..at + rows],
                    &mut kv,
                    1,
                    &vec![1; rows],
                    None,
                    None,
                )
                .unwrap();
                at += rows;
                let row = expected.row(at - 1);
                let error = logits
                    .row(0)
                    .iter()
                    .zip(row)
                    .map(|(d, h)| (d - h).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    error < 2e-2,
                    "mixed {mixed}, position {at}: the device is {error} from the batch forward"
                );
            }
            for layer in 0..2 {
                assert!(
                    kv.caps[layer] <= 2 * window,
                    "mixed {mixed}, layer {layer}: room for {} positions after {}",
                    kv.caps[layer],
                    ids.len()
                );
            }
        }
    }

    /// FP32 feeds of more rows than the fused kernel takes run the cuBLAS
    /// path, which scores only the keys from the first row's window on and
    /// still equals the batch forward.
    #[test]
    fn the_fp32_prompt_path_skips_keys_before_the_window_or_skips_without_device() {
        if cuda_or_skip().is_none() {
            return;
        }
        let window = 5;
        let ids: Vec<u32> = (0..60).map(|i| (i * 5 % 32) as u32).collect();
        let cpu = window_model(false, window);
        let (expected, _) = cpu.forward_train(&[&ids[..]]).unwrap();
        let mut gpu = window_model(false, window);
        gpu.to_cuda(0, 8192).unwrap();
        let context = gpu.device.clone().unwrap();
        let mut kv = DeviceKv::new(&gpu, &context, 1).unwrap();
        SCORED_HISTORY.set(0);
        for at in (0..ids.len()).step_by(20) {
            let logits = decode(
                &gpu,
                &context,
                &ids[at..at + 20],
                &mut kv,
                20,
                &[1; 20],
                None,
                None,
            )
            .unwrap();
            for row in 0..20 {
                let error = logits
                    .row(row)
                    .iter()
                    .zip(expected.row(at + row))
                    .map(|(d, h)| (d - h).abs())
                    .fold(0.0f32, f32::max);
                assert!(error < 1e-3, "position {}: {error}", at + row);
            }
        }
        assert!(
            SCORED_HISTORY.get() < 20 + window,
            "scored {} keys for 20 queries",
            SCORED_HISTORY.get()
        );
    }

    fn argmax(logits: &[f32]) -> u32 {
        (0..logits.len())
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .unwrap() as u32
    }

    fn assert_logits(label: &str, device: &[f32], host: &[f32]) {
        for (i, (d, h)) in device.iter().zip(host).enumerate() {
            assert!((d - h).abs() < 1e-3, "{label}[{i}]: device {d}, host {h}");
        }
    }

    /// A device decoder against the host one, token for token, then a fork
    /// of each continued after the original has moved on.
    fn decode_matches_the_host(kinds: &[crate::mixer::MixerKind]) {
        decode_model_matches_the_host(gated_delta_model(kinds));
    }

    fn decode_model_matches_the_host(cpu: crate::TransformerLm) {
        use crate::mixer::MixerKind;
        if cuda_or_skip().is_none() {
            return;
        }
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        let (mut host, mut device) = (cpu.decoder(), gpu.decoder());
        host.feed(&[3, 8, 1, 5, 2]).unwrap();
        device.feed(&[3, 8, 1, 5, 2]).unwrap();
        let (mut host_fork, mut device_fork) = (host.fork().unwrap(), device.fork().unwrap());
        for step in 0..8 {
            let expected = host.logits().unwrap().to_vec();
            assert_logits(&format!("step {step}"), device.logits().unwrap(), &expected);
            let id = argmax(&expected);
            host.push(id).unwrap();
            device.push(id).unwrap();
        }
        for step in 0..4 {
            let expected = host_fork.logits().unwrap().to_vec();
            assert_logits(
                &format!("fork step {step}"),
                device_fork.logits().unwrap(),
                &expected,
            );
            let id = (step as u32 * 7 + 1) % 24;
            host_fork.push(id).unwrap();
            device_fork.push(id).unwrap();
        }

        // Ragged prompts: the shorter one is padded on the left on the device.
        let prompts: [&[u32]; 2] = [&[9, 4, 4, 0, 11], &[2, 6]];
        let mut batch = gpu.batch_decoder(2).unwrap();
        batch.feed(&prompts).unwrap();
        let mut singles: Vec<_> = prompts
            .iter()
            .map(|prompt| {
                let mut single = cpu.decoder();
                single.feed(prompt).unwrap();
                single
            })
            .collect();
        for step in 0..4 {
            let mut ids = Vec::new();
            for (sequence, single) in singles.iter_mut().enumerate() {
                let expected = single.logits().unwrap().to_vec();
                let label = format!("batch {sequence} step {step}");
                assert_logits(&label, batch.logits(sequence).unwrap(), &expected);
                ids.push(argmax(&expected));
                single.push(argmax(&expected)).unwrap();
            }
            batch.push(&ids).unwrap();
        }

        // Speculative decoding rewinds the target past rejected drafts,
        // which a recurrent state does by re-prefilling from position 0.
        let draft = gated_delta_model(&[MixerKind::Attention, MixerKind::Attention]);
        let mut greedy = crate::sampling::Sampler::greedy();
        let expected = cpu
            .generate_speculative_with(&draft, &[3, 8, 1], 10, 3, &mut greedy)
            .unwrap();
        let actual = gpu
            .generate_speculative_with(&draft, &[3, 8, 1], 10, 3, &mut greedy)
            .unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn gated_delta_decode_matches_the_host_decoder_or_skips_without_device() {
        use crate::mixer::MixerKind;
        decode_matches_the_host(&[MixerKind::GatedDelta, MixerKind::GatedDelta]);
    }

    #[test]
    fn a_hybrid_decoder_on_the_device_matches_the_host_or_skips_without_device() {
        use crate::mixer::MixerKind;
        decode_matches_the_host(&[MixerKind::GatedDelta, MixerKind::Attention]);
    }

    #[test]
    fn mla_decode_matches_the_host_decoder_or_skips_without_device() {
        use crate::mixer::MixerKind;
        decode_matches_the_host(&[MixerKind::Mla, MixerKind::Mla]);
    }

    #[test]
    fn a_gated_delta_mla_attention_decoder_on_the_device_matches_the_host_or_skips_without_device()
    {
        use crate::mixer::MixerKind;
        decode_matches_the_host(&[MixerKind::GatedDelta, MixerKind::Mla, MixerKind::Attention]);
    }

    /// A fork, then the original rewound partway: an MLA cache is per
    /// position, so it keeps any prefix.
    #[test]
    fn a_forked_mla_decoder_continues_identically_or_skips_without_device() {
        use crate::mixer::MixerKind;
        if cuda_or_skip().is_none() {
            return;
        }
        let cpu = gated_delta_model(&[MixerKind::Mla, MixerKind::Attention]);
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        let mut device = gpu.decoder();
        device.feed(&[3, 8, 1, 5, 2, 7]).unwrap();
        let mut fork = device.fork().unwrap();
        for id in [4, 9, 0] {
            device.push(id).unwrap();
        }
        let mut host = cpu.decoder();
        host.feed(&[3, 8, 1, 5, 2, 7]).unwrap();
        for step in 0..3 {
            let expected = host.logits().unwrap().to_vec();
            assert_logits(
                &format!("fork step {step}"),
                fork.logits().unwrap(),
                &expected,
            );
            let id = argmax(&expected);
            host.push(id).unwrap();
            fork.push(id).unwrap();
        }
        device.rewrite(4, &[11]).unwrap();
        let mut host = cpu.decoder();
        host.feed(&[3, 8, 1, 5, 11]).unwrap();
        assert_logits(
            "after truncate",
            device.logits().unwrap(),
            host.logits().unwrap(),
        );
    }

    /// The query goes through `W_UK` once (`mla_absorb`), not once a history
    /// chunk inside `mla_decode` as in 6.0. A 600-id prompt spans three
    /// chunks; both forms agree to 1e-5, FP32 and with the BF16 latent.
    #[test]
    fn absorbing_the_query_once_matches_the_6_0_kernel_or_skips_without_device() {
        use crate::mixer::MixerKind;
        if cuda_or_skip().is_none() {
            return;
        }
        let prompt: Vec<u32> = (0..600).map(|i| (i * 7 % 31) as u32).collect();
        for mixed in [false, true] {
            let mut model = crate::TransformerLm::builder()
                .vocab_size(32)
                .d_model(64)
                .n_layers(2)
                .heads(2, 2, 32)
                .d_ff(64)
                .moe_layers(Vec::<usize>::new())
                .max_seq_len(640)
                .mixers([MixerKind::Mla, MixerKind::Mla])
                .mla(crate::mla::MlaConfig::new(2, 32, 32, 64, 16))
                .seed(77)
                .mixed_precision(mixed)
                .build()
                .unwrap();
            model.to_cuda(0, 8192).unwrap();
            let steps = |per_chunk: bool| {
                MLA_ABSORB_PER_CHUNK.set(per_chunk);
                let mut decoder = model.decoder();
                decoder.feed(&prompt).unwrap();
                let mut all = Vec::new();
                for id in [4, 9, 0] {
                    all.extend_from_slice(decoder.logits().unwrap());
                    decoder.push(id).unwrap();
                }
                all.extend_from_slice(decoder.logits().unwrap());
                MLA_ABSORB_PER_CHUNK.set(false);
                all
            };
            let (old, new) = (steps(true), steps(false));
            let error = old
                .iter()
                .zip(&new)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                error < 1e-5,
                "mixed {mixed}: absorbed once is {error} from 6.0"
            );
        }
    }

    /// A prompt past one score tile, then a few steps. In FP32 the split
    /// decode kernel takes every row, over several history chunks, and
    /// holds the host's 1e-3. Under mixed precision the prompt takes the
    /// flash kernel and the latent cache is BF16: the bar is the flash
    /// tests', no worse against the FP32 host than twice the three-kernel
    /// path with flash off (BF16 cache, split kernel for the prompt too), and
    /// under 1e-2 either way.
    #[test]
    fn a_long_mla_prompt_decodes_like_the_host_or_skips_without_device() {
        use crate::mixer::MixerKind;
        if cuda_or_skip().is_none() {
            return;
        }
        let model = |mixed: bool| {
            crate::TransformerLm::builder()
                .vocab_size(32)
                .d_model(64)
                .n_layers(2)
                .heads(2, 2, 32)
                .d_ff(64)
                .moe_layers(Vec::<usize>::new())
                .max_seq_len(640)
                .mixers([MixerKind::Mla, MixerKind::Mla])
                .mla(crate::mla::MlaConfig::new(2, 32, 32, 64, 16))
                .seed(77)
                .mixed_precision(mixed)
                .build()
                .unwrap()
        };
        let prompt: Vec<u32> = (0..600).map(|i| (i * 7 % 31) as u32).collect();
        let steps = |model: &crate::TransformerLm| {
            let mut decoder = model.decoder();
            decoder.feed(&prompt).unwrap();
            let mut all = Vec::new();
            for id in [4, 9, 0] {
                all.extend_from_slice(decoder.logits().unwrap());
                decoder.push(id).unwrap();
            }
            all.extend_from_slice(decoder.logits().unwrap());
            all
        };
        let host = steps(&model(false));
        let error = |device: &[f32]| {
            device
                .iter()
                .zip(&host)
                .map(|(d, h)| (d - h).abs())
                .fold(0.0f32, f32::max)
        };

        let mut wide = model(false);
        wide.to_cuda(0, 8192).unwrap();
        let wide_error = error(&steps(&wide));
        assert!(
            wide_error < 1e-3,
            "FP32 device decode is {wide_error} from the host"
        );

        let mut fused = model(true);
        fused.to_cuda(0, 8192).unwrap();
        let fused_error = error(&steps(&fused));
        crate::cuda_flash::OFF_ON_THIS_THREAD.set(true);
        let mut split = model(true);
        split.to_cuda(0, 8192).unwrap();
        let split_logits = steps(&split);
        crate::cuda_flash::OFF_ON_THIS_THREAD.set(false);
        let split_error = error(&split_logits);
        assert!(
            fused_error <= 2.0 * split_error && fused_error < 1e-2 && split_error < 1e-2,
            "mixed-precision MLA decode: flash prompt {fused_error}, split prompt {split_error}"
        );
    }

    #[test]
    fn self_speculative_output_equals_greedy_output_on_the_device_or_skips_without_device() {
        use crate::mixer::MixerKind;
        use crate::mtp::MtpConfig;
        if cuda_or_skip().is_none() {
            return;
        }
        let kinds = [MixerKind::GatedDelta, MixerKind::Mla, MixerKind::Attention];
        for mixer in [MixerKind::Attention, MixerKind::Mla] {
            let mut gpu = gated_delta_builder(&kinds)
                .mtp(MtpConfig::new(2, mixer, 0.3))
                .build()
                .unwrap();
            gpu.to_cuda(0, 8192).unwrap();
            let (mut drafted, mut accepted) = (0, 0);
            for prompt in [&[3u32, 8, 1][..], &[9, 4, 4, 0, 11], &[2], &[5, 5, 5, 5]] {
                let mut greedy = gpu.decoder();
                greedy.feed(prompt).unwrap();
                let expected: Vec<u32> = (0..12)
                    .map(|_| {
                        let id = argmax(greedy.logits().unwrap());
                        greedy.push(id).unwrap();
                        id
                    })
                    .collect();
                let (actual, d, a) = gpu.self_speculative(prompt, 12, None).unwrap();
                assert_eq!(actual, expected, "prompt {prompt:?}, MTP {mixer:?}");
                drafted += d;
                accepted += a;
            }
            assert!(drafted > 0, "the head drafted nothing");
            // An untrained head is rejected more often than not, so both the
            // rewind and the accepted-prefix paths run.
            assert!(accepted < drafted, "{accepted} of {drafted} accepted");
        }
    }

    #[test]
    fn an_mtp_head_decodes_on_the_device_like_the_host_or_skips_without_device() {
        use crate::mixer::MixerKind;
        use crate::mtp::MtpConfig;
        if cuda_or_skip().is_none() {
            return;
        }
        let kinds = [MixerKind::Attention];
        for mixer in [MixerKind::Attention, MixerKind::Mla] {
            let host = gated_delta_builder(&kinds)
                .mtp(MtpConfig::new(1, mixer, 0.3))
                .build()
                .unwrap();
            let mut gpu = host.clone();
            gpu.to_cuda(0, 8192).unwrap();
            let context = gpu.device.clone().unwrap();
            let head = host.mtp.as_ref().unwrap();
            let d_model = host.config.d_model;
            let mut state = host.mixer_state(&head.block.mixer);
            let mut kv = DeviceKv::of_blocks(&[&head.block], false, &context, 1).unwrap();
            // A prompt's rows, then one at a time, then a cut and a refeed.
            for (rows, cut) in [(5, None), (1, None), (2, Some(6)), (3, None)] {
                if let Some(cut) = cut {
                    state.truncate(cut);
                    kv.truncate(cut);
                }
                let ids: Vec<u32> = (0..rows).map(|i| (i * 5 + 3) as u32 % 16).collect();
                let hidden: Vec<f32> = (0..rows * d_model)
                    .map(|i| ((i * 37 % 101) as f32 / 50.0) - 1.0)
                    .collect();
                let input = Matrix::from_vec(rows, d_model, hidden.clone());
                let expected = head
                    .forward_cached(&input, &host.embedding.forward(&ids).unwrap(), &mut state)
                    .unwrap();
                let last = Matrix::from_vec(1, d_model, expected.row(rows - 1).to_vec());
                let expected_logits = host.head_forward(&host.final_norm.forward(&last));
                let (output, logits) = decode_mtp(&gpu, &context, &hidden, &ids, &mut kv).unwrap();
                for (a, b) in [(&output, &expected), (&logits, &expected_logits)] {
                    let error = a
                        .data
                        .iter()
                        .zip(&b.data)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max);
                    assert!(error < 1e-3, "MTP {mixer:?}: {error}");
                }
            }
            assert_eq!(kv.len(), state.len());
        }
    }

    /// Measurement, not a check (`--ignored --nocapture`): trains a small
    /// hybrid with a depth-2 MLA MTP head on this crate's source bytes on the
    /// device for a few minutes, then times plain greedy decode against
    /// self-speculative decode on held-out prompts and prints the acceptance
    /// rate. Recorded in `docs/baseline.md` (Phase 5.4).
    #[test]
    #[ignore]
    fn measure_self_speculative_decode_on_a_trained_model() {
        use crate::mixer::MixerKind;
        use crate::mtp::MtpConfig;
        use std::time::Instant;
        if cuda_or_skip().is_none() {
            return;
        }
        let steps: usize = std::env::var("SPEC_STEPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1500);
        let mut text = Vec::new();
        let mut paths: Vec<_> = std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/src"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e == "rs"))
            .collect();
        paths.sort();
        for path in paths {
            text.extend(std::fs::read(path).unwrap().into_iter().map(u32::from));
        }
        // The last tenth is held out for the prompts.
        let split = text.len() * 9 / 10;
        let kinds = [
            MixerKind::GatedDelta,
            MixerKind::Mla,
            MixerKind::GatedDelta,
            MixerKind::Mla,
        ];
        let mut model = crate::TransformerLm::builder()
            .vocab_size(256)
            .d_model(256)
            .n_layers(kinds.len())
            .heads(4, 2, 64)
            .d_ff(768)
            .moe_layers(Vec::<usize>::new())
            .max_seq_len(512)
            .mixers(kinds)
            .mla(crate::mla::MlaConfig::new(4, 32, 32, 64, 128))
            .gated_delta(crate::gated_delta::GatedDeltaConfig {
                n_heads: 4,
                key_dim: 64,
                value_dim: 64,
                ..crate::gated_delta::GatedDeltaConfig::default()
            })
            .mtp(MtpConfig::new(2, MixerKind::Mla, 0.3))
            .optimizer(crate::optimizers::Optimizer::adam(1e-3))
            .seed(5)
            .build()
            .unwrap();
        // `SPEC_MODEL=<path>` keeps the trained model there and reuses it.
        let saved = std::env::var("SPEC_MODEL").ok();
        let trained = saved
            .as_ref()
            .filter(|path| std::path::Path::new(path).exists());
        if let Some(path) = trained {
            model = crate::TransformerLm::load_bin(path).unwrap();
        }
        model.to_cuda(0, 8192).unwrap();
        let steps = if trained.is_some() { 0 } else { steps };
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |bound: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % bound as u64) as usize
        };
        let start = Instant::now();
        for step in 1..=steps {
            let windows: Vec<&[u32]> = (0..16)
                .map(|_| {
                    let at = next(split - 256);
                    &text[at..at + 256]
                })
                .collect();
            let loss = model.train_step(&windows).unwrap();
            if step % 250 == 0 {
                eprintln!(
                    "step {step} loss {:.3} mtp {:.3} {:.0}s",
                    loss.lm_loss,
                    loss.mtp_loss,
                    start.elapsed().as_secs_f64()
                );
            }
        }
        if let (Some(path), None) = (&saved, trained) {
            model
                .save_bin(path, crate::transformer::Precision::F32)
                .unwrap();
        }
        let new_tokens = 128;
        let prompts: Vec<&[u32]> = (0..8)
            .map(|i| {
                // Fixed, so a saved model sees the same prompts.
                let at = split + (i * 7919 + 13) % (text.len() - split - 64);
                &text[at..at + 64]
            })
            .collect();
        // Warm both paths once.
        let mut greedy = crate::sampling::Sampler::greedy();
        model.generate(prompts[0], 8, &mut greedy).unwrap();
        model.self_speculative(prompts[0], 8, None).unwrap();
        let (mut plain, mut speculative, mut drafted, mut accepted, mut same) = (0.0, 0.0, 0, 0, 0);
        for prompt in &prompts {
            let clock = Instant::now();
            let expected = model.generate(prompt, new_tokens, &mut greedy).unwrap();
            plain += clock.elapsed().as_secs_f64();
            let clock = Instant::now();
            let (actual, d, a) = model.self_speculative(prompt, new_tokens, None).unwrap();
            speculative += clock.elapsed().as_secs_f64();
            drafted += d;
            accepted += a;
            same += usize::from(actual == expected);
        }
        let tokens = (new_tokens * prompts.len()) as f64;
        eprintln!(
            "{steps} steps in {:.0}s; greedy {:.0} tok/s, self-speculative {:.0} tok/s ({:.2}x); \
             {accepted} of {drafted} drafts accepted ({:.1}%), {:.2} ids a trunk pass; \
             {same} of {} outputs identical to greedy",
            start.elapsed().as_secs_f64() - plain - speculative,
            tokens / plain,
            tokens / speculative,
            plain / speculative,
            100.0 * accepted as f64 / drafted.max(1) as f64,
            tokens / (tokens - accepted as f64),
            prompts.len()
        );
    }

    #[test]
    fn an_mtp_train_step_on_the_device_matches_the_host_or_skips_without_device() {
        use crate::mixer::MixerKind;
        use crate::mtp::MtpConfig;
        let mtp = MtpConfig::new(2, MixerKind::Mla, 0.3);
        model_train_step_matches_the_host(
            gated_delta_builder(&[MixerKind::GatedDelta, MixerKind::Mla])
                .mtp(mtp)
                .build()
                .unwrap(),
        );

        // BF16 activations: the losses and the gradient norm track the host.
        if cuda_or_skip().is_none() {
            return;
        }
        let mut cpu = gated_delta_builder(&[MixerKind::Mla, MixerKind::Attention])
            .mtp(MtpConfig::new(2, MixerKind::Attention, 0.3))
            .build()
            .unwrap();
        cpu.set_mixed_precision(true);
        let mut gpu = cpu.clone();
        gpu.to_cuda(0, 8192).unwrap();
        let batch = crate::batch::TokenBatch::new(&[
            vec![3u32, 8, 1, 5, 2, 7, 9],
            vec![9, 4, 4, 0, 11, 6, 2],
        ])
        .unwrap();
        cpu.zero_grad();
        gpu.zero_grad();
        let host = cpu.accumulate_step(&batch).unwrap();
        let device = gpu.accumulate_step(&batch).unwrap();
        for (name, host, device) in [
            ("loss", host.lm_loss, device.lm_loss),
            ("MTP loss", host.mtp_loss, device.mtp_loss),
        ] {
            assert!(
                (host - device).abs() <= 2e-2 * host,
                "BF16 {name}: {device} on the device vs {host} on the host"
            );
        }
        let (host, device) = (cpu.grad_norm().unwrap(), gpu.grad_norm().unwrap());
        assert!(
            (device - host).abs() <= 2e-2 * host,
            "BF16 gradient norm: {device} on the device vs {host} on the host"
        );
    }
}
