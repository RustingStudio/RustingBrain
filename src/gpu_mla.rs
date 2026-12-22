//! Device path of [`Mla`]: the latent projections and head layout around the
//! attention core the plain mixer already runs.
//!
//! The forward pass assembles an ordinary `[Q | K | V]` buffer with
//! `heads = kv_heads = H` and `head_dim = d_n + d_r`, key head `h` being
//! `[k_n,h ; k_r]`, so [`attend`] and its backward run unchanged. That needs
//! `d_v = d_n + d_r`, which the Kaze shape has.

use crate::cuda_training::{cfg, cuda_err};
use crate::gpu_model::{
    Act, FlashMask, FlashShape, Gpu, Joined, attend, chunk_rows, join_rows, rope_at,
};
use crate::gpu_transformer::{
    gemm_lhs_transposed_batched, gemm_plain_batched, gemm_rhs_transposed_batched,
};
use crate::matrix::Matrix;
use crate::mixer::MixerState;
use crate::mla::Mla;
use crate::network::NetworkError;
use cudarc::driver::{CudaSlice, CudaViewMut, PushKernelArg};

/// What the backward pass reads again.
pub(crate) struct MlaDeviceCache {
    /// `X W_DKV^T` before its norm, and the norm's inverse RMS per row.
    pub(crate) latent_raw: CudaSlice<f32>,
    pub(crate) latent_inverse_rms: CudaSlice<f32>,
    /// `C`, the GEMM operand of the up projections.
    pub(crate) latent: Act,
    pub(crate) qkv: Act,
    pub(crate) log_sum_exp: CudaSlice<f32>,
    pub(crate) merged: Act,
    /// Set on a carried chunk: `latent`, `qkv` and `log_sum_exp` then cover
    /// each sequence's cached history joined ahead of its chunk.
    pub(crate) joined: Option<Joined>,
}

impl Gpu<'_> {
    /// [`strided_copy`](crate::cuda_training) for every row: `groups` slices
    /// of `len`, `(stride, start, group stride)` on each side.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn strided_copy(
        &self,
        dst: &mut Act,
        dst_at: (usize, usize, usize),
        src: &Act,
        src_at: (usize, usize, usize),
        rows: usize,
        groups: usize,
        len: usize,
        add: bool,
    ) -> Result<(), NetworkError> {
        let (dst_narrow, src_narrow) = (dst.is_narrow() as i32, src.is_narrow() as i32);
        unsafe {
            self.context
                .stream
                .launch_builder(&self.context.model.strided_copy)
                .arg(dst.destination())
                .arg(&src.all())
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
                .arg(&src_narrow)
                .arg(&(add as i32))
                .launch(cfg(rows * groups * len))
                .map_err(cuda_err("MLA strided copy kernel"))?;
        }
        Ok(())
    }
}

/// `residual += residual_scale * MLA(normed)`, over `sequences` causal
/// sequences of `seq_len` rows. A row `valid` flags zero (padding, or a hole
/// of a depth-routed pass) is neither a query nor a key; `None` flags none.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward(
    gpu: &Gpu<'_>,
    mla: &Mla,
    normed: &Act,
    residual: &mut CudaSlice<f32>,
    valid: Option<&CudaSlice<i32>>,
    rows: usize,
    seq_len: usize,
    sequences: usize,
    residual_scale: f32,
    carry: Option<&mut [MixerState]>,
) -> Result<MlaDeviceCache, NetworkError> {
    let config = mla.config();
    let (heads, content, rope_dim, value_dim, rank) = (
        config.n_heads,
        config.content_dim,
        config.rope_dim,
        config.value_dim,
        config.kv_rank,
    );
    let head_dim = content + rope_dim;
    if value_dim != head_dim {
        return Err(NetworkError::InvalidConfig(format!(
            "the device MLA path needs value_dim == content_dim + rope_dim, got {value_dim} \
             and {head_dim}"
        )));
    }
    let d_model = mla.query.weight.value.cols;
    let narrow = gpu.context.mixed_precision;
    let query_width = heads * head_dim;
    let fused = gpu
        .context
        .flash
        .as_ref()
        .filter(|_| crate::cuda_flash::eligible(narrow, head_dim));

    // Query and the shared RoPE key read the input, so they are one GEMM; the
    // down projection is its own, because the norm after it wants a
    // contiguous buffer.
    let query_rope_width = query_width + rope_dim;
    let mut query_rope = gpu.act(rows * query_rope_width, false)?;
    let weights = gpu.pack(&[&mla.query, &mla.rope_key], narrow)?;
    gpu.linear_packed_act(
        &weights.all(),
        query_rope_width,
        d_model,
        &normed.all(),
        narrow,
        &mut query_rope,
        rows,
    )?;
    let mut latent_raw = gpu.uninit(rows * rank)?;
    let weights = gpu.pack(&[&mla.down], narrow)?;
    gpu.linear_packed(
        &weights.all(),
        rank,
        d_model,
        &normed.all(),
        narrow,
        &mut latent_raw,
        rows,
        0.0,
    )?;
    let norm_weight = gpu.upload(&mla.latent_norm.weight.value.data)?;
    let (latent, latent_inverse_rms, _) = gpu.rmsnorm(
        &latent_raw,
        &norm_weight.as_view(),
        rows,
        rank,
        mla.latent_norm.eps,
        narrow,
        false,
    )?;

    // RoPE on each head's `q_r` and on the one `k_r`, from each sequence's
    // own position on a carried chunk.
    let tables = gpu.rope_tables(&mla.rope)?;
    let offsets: Option<Vec<usize>> = carry.as_deref().map(|states| {
        states
            .iter()
            .map(|state| match state {
                MixerState::Mla(cache) => cache.len(),
                _ => usize::MAX,
            })
            .collect()
    });
    let reach = offsets
        .as_ref()
        .map_or(0, |offsets| offsets.iter().copied().max().unwrap_or(0));
    if reach.saturating_add(seq_len) > mla.rope.max_seq_len() {
        return Err(NetworkError::SequenceTooLong {
            length: reach.saturating_add(seq_len),
            max_seq_len: mla.rope.max_seq_len(),
        });
    }
    for head in 0..=heads {
        let offset = if head == heads {
            query_width
        } else {
            head * head_dim + content
        };
        match &offsets {
            Some(offsets) => rope_at(
                gpu,
                &mut query_rope,
                &tables,
                offsets,
                seq_len,
                1,
                rope_dim,
                1.0,
                query_rope_width,
                offset,
            )?,
            None => gpu.rope(
                &mut query_rope,
                &tables,
                rows,
                1,
                rope_dim,
                seq_len,
                1.0,
                query_rope_width,
                offset,
            )?,
        }
    }

    // A carried chunk's core runs over each sequence's cached latents and
    // rope keys joined ahead of its own rows, with zero queries there, as
    // `Mla::forward_train_carried` does; the chunk then joins the cache.
    let (latent, query_rope, before, joined_valid) = match (carry, &offsets) {
        (Some(states), Some(offsets)) => {
            let before = offsets[0];
            if offsets.iter().any(|&offset| offset != before) || states.len() != sequences {
                return Err(NetworkError::InvalidConfig(
                    "the device MLA path carries sequences of one length, one state each".into(),
                ));
            }
            // ponytail: downloads flags the host built, as the carried
            // attention and Gated DeltaNet paths do; the chunk's latents are
            // downloaded below anyway. Thread host flags through
            // `forward_mixer` if a profile shows this sync.
            let flags = match valid {
                Some(valid) => gpu.download_signed(valid)?,
                None => vec![1; rows],
            };
            let mut caches = Vec::with_capacity(sequences);
            let (mut latents, mut rope_keys) = (Vec::new(), Vec::new());
            let mut joined_flags = Vec::with_capacity(sequences * (before + seq_len));
            for (sequence, state) in states.iter_mut().enumerate() {
                let MixerState::Mla(cache) = state else {
                    return Err(NetworkError::InvalidConfig(
                        "a carried state does not match its layer".into(),
                    ));
                };
                latents.extend_from_slice(cache.latents());
                rope_keys.extend_from_slice(cache.rope_keys());
                joined_flags.extend(cache.valid().iter().map(|&valid| i32::from(valid)));
                joined_flags.extend_from_slice(&flags[sequence * seq_len..][..seq_len]);
                caches.push(cache);
            }
            let joined_latent = join_rows(
                gpu, &latent, &latents, before, seq_len, sequences, rank, 0, rank,
            )?;
            let joined_query_rope = join_rows(
                gpu,
                &query_rope,
                &rope_keys,
                before,
                seq_len,
                sequences,
                query_rope_width,
                query_width,
                rope_dim,
            )?;
            let chunk_latent = gpu.download(&gpu.widened(&latent, rows * rank)?)?;
            let chunk_rope = gpu.download(&gpu.widened(&query_rope, rows * query_rope_width)?)?;
            for (sequence, cache) in caches.into_iter().enumerate() {
                let rows = sequence * seq_len..(sequence + 1) * seq_len;
                let own: Vec<bool> = rows.clone().map(|row| flags[row] != 0).collect();
                let latents = chunk_latent[rows.start * rank..rows.end * rank].to_vec();
                let keys = rows
                    .flat_map(|row| &chunk_rope[row * query_rope_width + query_width..][..rope_dim])
                    .copied()
                    .collect();
                cache.append_flags(
                    &Matrix::from_vec(seq_len, rank, latents),
                    &Matrix::from_vec(seq_len, rope_dim, keys),
                    &own,
                )?;
            }
            let joined_valid = gpu.upload_flags(&joined_flags)?;
            (
                joined_latent,
                joined_query_rope,
                Some(before),
                Some(joined_valid),
            )
        }
        _ => (latent, query_rope, None, None),
    };
    let (chunk_rows_count, chunk_len) = (rows, seq_len);
    let seq_len = seq_len + before.unwrap_or(0);
    let rows = sequences * seq_len;

    // K_n and V from the latent, one GEMM.
    let up_width = heads * (content + value_dim);
    let mut up = gpu.act(rows * up_width, false)?;
    let weights = gpu.pack(&[&mla.key_up, &mla.value_up], narrow)?;
    gpu.linear_packed_act(
        &weights.all(),
        up_width,
        rank,
        &latent.all(),
        narrow,
        &mut up,
        rows,
    )?;

    // The `[Q | K | V]` buffer the attention core reads.
    let qkv_width = 3 * query_width;
    let mut qkv = gpu.act(rows * qkv_width, narrow && fused.is_some())?;
    let rows_of = |width: usize, start: usize, group: usize| (width, start, group);
    gpu.strided_copy(
        &mut qkv,
        rows_of(qkv_width, 0, 0),
        &query_rope,
        rows_of(query_rope_width, 0, 0),
        rows,
        1,
        query_width,
        false,
    )?;
    gpu.strided_copy(
        &mut qkv,
        rows_of(qkv_width, query_width, head_dim),
        &up,
        rows_of(up_width, 0, content),
        rows,
        heads,
        content,
        false,
    )?;
    gpu.strided_copy(
        &mut qkv,
        rows_of(qkv_width, query_width + content, head_dim),
        &query_rope,
        rows_of(query_rope_width, query_width, 0),
        rows,
        heads,
        rope_dim,
        false,
    )?;
    gpu.strided_copy(
        &mut qkv,
        rows_of(qkv_width, 2 * query_width, 0),
        &up,
        rows_of(up_width, heads * content, 0),
        rows,
        1,
        query_width,
        false,
    )?;

    let (log_sum_exp, merged) = attend(
        gpu,
        fused,
        &qkv,
        rows,
        seq_len,
        sequences,
        heads,
        heads,
        head_dim,
        true,
        narrow,
        FlashMask {
            valid: joined_valid.as_ref().or(valid),
            window: 0,
        },
    )?;

    let (merged, joined) = match (before, joined_valid) {
        (Some(before), Some(valid)) => (
            chunk_rows(gpu, &merged, before, chunk_len, sequences, query_width)?,
            Some(Joined {
                before,
                offsets: offsets.unwrap_or_default(),
                valid,
                merged,
            }),
        ),
        _ => (merged, None),
    };
    let rows = chunk_rows_count;
    let output_weight = gpu.pack(&[&mla.output], merged.is_narrow())?;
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

    Ok(MlaDeviceCache {
        latent_raw,
        latent_inverse_rms,
        latent,
        qkv,
        log_sum_exp,
        merged,
        joined,
    })
}

/// Accumulates the six projection gradients, adds the latent norm's scale
/// gradient into `grad_norm` (the norm weight stays on the host, like the
/// block norms), and returns `dL/dnormed` in FP32. `grad_output` is narrow
/// exactly when `cache.merged` is, the way the plain mixer's is. `valid` is
/// the forward pass's; a carried chunk keeps its own joined flags.
#[allow(clippy::too_many_arguments)]
pub(crate) fn backward(
    gpu: &Gpu<'_>,
    mla: &mut Mla,
    cache: &MlaDeviceCache,
    normed: &Act,
    grad_output: &Act,
    grad_norm: &mut CudaViewMut<'_, f32>,
    valid: Option<&CudaSlice<i32>>,
    rows: usize,
    seq_len: usize,
    sequences: usize,
) -> Result<CudaSlice<f32>, NetworkError> {
    let config = mla.config();
    let (heads, content, rope_dim, rank) = (
        config.n_heads,
        config.content_dim,
        config.rope_dim,
        config.kv_rank,
    );
    let head_dim = content + rope_dim;
    let d_model = mla.query.weight.value.cols;
    let narrow = gpu.context.mixed_precision;
    let query_width = heads * head_dim;
    let query_rope_width = query_width + rope_dim;
    let up_width = heads * content + query_width;
    let qkv_width = 3 * query_width;

    // ponytail: every weight is packed again here rather than kept from the
    // forward pass; keep the packs in the block cache once dispatch lands.
    let merged_narrow = cache.merged.is_narrow();
    debug_assert_eq!(grad_output.is_narrow(), merged_narrow);
    let output_weight = gpu.pack(&[&mla.output], merged_narrow)?;
    let mut grad_merged = gpu.act(rows * query_width, merged_narrow)?;
    gpu.linear_packed_backward_input(
        &output_weight.all(),
        d_model,
        query_width,
        &grad_output.all(),
        merged_narrow,
        merged_narrow,
        grad_merged.destination(),
        rows,
        0.0,
    )?;
    gpu.accumulate_projection_grad(
        &mut mla.output,
        &grad_output.all(),
        &cache.merged.all(),
        merged_narrow,
        rows,
    )?;

    // A carried chunk's core covered its history too; those rows' outputs
    // reached nothing.
    let (core_rows, core_len, attended, grad_core, core_valid) = match &cache.joined {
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
            Some(&joined.valid),
        ),
        None => (rows, seq_len, &cache.merged, grad_merged, valid),
    };
    let mask = FlashMask {
        valid: core_valid,
        window: 0,
    };
    let grad_qkv = attend_backward(
        gpu, cache, attended, &grad_core, core_rows, core_len, sequences, heads, head_dim, mask,
    )?;

    // Undo the `[Q | K | V]` assembly. Every head's key carries the one
    // shared `k_r`, so those gradients sum, one head at a time.
    let mut grad_query_rope = gpu.act(core_rows * query_rope_width, false)?;
    let mut grad_up = gpu.act(core_rows * up_width, false)?;
    let rows_of = |width: usize, start: usize, group: usize| (width, start, group);
    gpu.strided_copy(
        &mut grad_query_rope,
        rows_of(query_rope_width, 0, 0),
        &grad_qkv,
        rows_of(qkv_width, 0, 0),
        core_rows,
        1,
        query_width,
        false,
    )?;
    for head in 0..heads {
        gpu.strided_copy(
            &mut grad_query_rope,
            rows_of(query_rope_width, query_width, 0),
            &grad_qkv,
            rows_of(qkv_width, query_width + head * head_dim + content, 0),
            core_rows,
            1,
            rope_dim,
            head > 0,
        )?;
    }
    gpu.strided_copy(
        &mut grad_up,
        rows_of(up_width, 0, content),
        &grad_qkv,
        rows_of(qkv_width, query_width, head_dim),
        core_rows,
        heads,
        content,
        false,
    )?;
    gpu.strided_copy(
        &mut grad_up,
        rows_of(up_width, heads * content, 0),
        &grad_qkv,
        rows_of(qkv_width, 2 * query_width, 0),
        core_rows,
        1,
        query_width,
        false,
    )?;

    let grad_query_rope = match &cache.joined {
        Some(joined) => chunk_rows(
            gpu,
            &grad_query_rope,
            joined.before,
            seq_len,
            sequences,
            query_rope_width,
        )?,
        None => grad_query_rope,
    };
    let mut grad_query_rope = grad_query_rope;
    let tables = gpu.rope_tables(&mla.rope)?;
    for head in 0..=heads {
        let offset = if head == heads {
            query_width
        } else {
            head * head_dim + content
        };
        match &cache.joined {
            Some(joined) => rope_at(
                gpu,
                &mut grad_query_rope,
                &tables,
                &joined.offsets,
                seq_len,
                1,
                rope_dim,
                -1.0,
                query_rope_width,
                offset,
            )?,
            None => gpu.rope(
                &mut grad_query_rope,
                &tables,
                rows,
                1,
                rope_dim,
                seq_len,
                -1.0,
                query_rope_width,
                offset,
            )?,
        }
    }

    // Through the up projections and the latent norm.
    // On a carried chunk the history rows' keys and values take gradient
    // into the up projections too; their latents are constants.
    let grad_up = gpu.narrowed(&grad_up.wide(), core_rows * up_width, narrow)?;
    let weights = gpu.pack(&[&mla.key_up, &mla.value_up], narrow)?;
    let mut grad_latent = gpu.uninit(core_rows * rank)?;
    gpu.linear_packed_backward_input(
        &weights.all(),
        up_width,
        rank,
        &grad_up.all(),
        narrow,
        false,
        &mut grad_latent,
        core_rows,
        0.0,
    )?;
    gpu.accumulate_packed_projection_grad(
        &mut [&mut mla.key_up, &mut mla.value_up],
        &grad_up.all(),
        &cache.latent.all(),
        narrow,
        core_rows,
    )?;
    let grad_latent = match &cache.joined {
        Some(joined) => {
            let joined_grad = gpu.narrowed(&grad_latent.as_view(), core_rows * rank, false)?;
            let grad = chunk_rows(gpu, &joined_grad, joined.before, seq_len, sequences, rank)?;
            gpu.widened(&grad, rows * rank)?
        }
        None => grad_latent,
    };
    let norm_weight = gpu.upload(&mla.latent_norm.weight.value.data)?;
    let (grad_latent_raw, _) = gpu.rmsnorm_backward(
        &cache.latent_raw,
        &grad_latent,
        &norm_weight,
        &cache.latent_inverse_rms,
        grad_norm,
        &grad_latent,
        false,
        None,
        rows,
        rank,
    )?;

    // The three projections of the input, into one gradient.
    let grad_query_rope = gpu.narrowed(&grad_query_rope.wide(), rows * query_rope_width, narrow)?;
    let grad_latent_raw = gpu.narrowed(&grad_latent_raw.as_view(), rows * rank, narrow)?;
    let mut grad_input = gpu.uninit(rows * d_model)?;
    let weights = gpu.pack(&[&mla.query, &mla.rope_key], narrow)?;
    gpu.linear_packed_backward_input(
        &weights.all(),
        query_rope_width,
        d_model,
        &grad_query_rope.all(),
        narrow,
        false,
        &mut grad_input,
        rows,
        0.0,
    )?;
    let weights = gpu.pack(&[&mla.down], narrow)?;
    gpu.linear_packed_backward_input(
        &weights.all(),
        rank,
        d_model,
        &grad_latent_raw.all(),
        narrow,
        false,
        &mut grad_input,
        rows,
        1.0,
    )?;
    gpu.accumulate_packed_projection_grad(
        &mut [&mut mla.query, &mut mla.rope_key],
        &grad_query_rope.all(),
        &normed.all(),
        narrow,
        rows,
    )?;
    gpu.accumulate_projection_grad(
        &mut mla.down,
        &grad_latent_raw.all(),
        &normed.all(),
        narrow,
        rows,
    )?;
    Ok(grad_input)
}

/// `dL/d[Q | K | V]` for causal self-attention with `heads = kv_heads`, in
/// the layout and precision the forward pass wrote `qkv`.
// ponytail: a copy of the plain mixer's attention backward with group 1; fold
// both into one shared `attend_backward` once the dispatch restructure merges.
#[allow(clippy::too_many_arguments)]
fn attend_backward(
    gpu: &Gpu<'_>,
    cache: &MlaDeviceCache,
    merged: &Act,
    grad_merged: &Act,
    rows: usize,
    seq_len: usize,
    sequences: usize,
    heads: usize,
    head_dim: usize,
    mask: FlashMask<'_>,
) -> Result<Act, NetworkError> {
    let scale = (head_dim as f32).sqrt().recip();
    let query_width = heads * head_dim;
    let qkv_width = 3 * query_width;
    let (key_base, value_base) = (query_width, 2 * query_width);
    let block_size = seq_len * seq_len;
    let narrow_qkv = cache.qkv.is_narrow();
    let mut grad_qkv = gpu.act(rows * qkv_width, narrow_qkv)?;
    if let Some(flash) = gpu.context.flash.as_ref().filter(|_| narrow_qkv) {
        let shape = FlashShape {
            rows,
            seq_len,
            kv_len: seq_len,
            sequences,
            heads,
            group: 1,
            qkv_width,
            kv_width: qkv_width,
            query_width,
            key_base,
            value_base,
            causal: true,
        };
        let mut delta = gpu.uninit(heads * rows)?;
        gpu.flash_attention_backward_masked(
            flash,
            &cache.qkv,
            &cache.qkv,
            merged,
            grad_merged,
            &cache.log_sum_exp,
            &mut delta,
            &grad_qkv,
            &grad_qkv,
            shape,
            scale,
            mask,
        )?;
        return Ok(grad_qkv);
    }

    let qkv = cache.qkv.wide();
    let grad_merged = grad_merged.wide();
    let mut probabilities = gpu.uninit(heads * sequences * block_size)?;
    for head in 0..heads {
        let base = head * head_dim;
        let mut scores = probabilities.slice_mut(head * sequences * block_size..);
        gemm_rhs_transposed_batched(
            gpu.context,
            &qkv.slice(base..),
            qkv_width,
            &qkv.slice(key_base + base..),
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
    // Masked scores rebuild as zero probabilities.
    gpu.attention_mask(
        &mut probabilities,
        None,
        mask,
        heads * sequences * seq_len,
        seq_len,
        seq_len,
        sequences,
        0,
    )?;
    gpu.probs_from_lse(
        &mut probabilities,
        &cache.log_sum_exp,
        heads * sequences * seq_len,
        seq_len,
        true,
    )?;

    let mut grad_scores = gpu.uninit(heads * sequences * block_size)?;
    {
        let mut grad_qkv = grad_qkv.wide_mut();
        gpu.context
            .stream
            .memset_zeros(&mut grad_qkv)
            .map_err(cuda_err("gradient clear"))?;
        for head in 0..heads {
            let base = head * head_dim;
            let upstream = grad_merged.slice(base..);
            let mut scores = grad_scores.slice_mut(head * sequences * block_size..);
            gemm_rhs_transposed_batched(
                gpu.context,
                &upstream,
                query_width,
                &qkv.slice(value_base + base..),
                qkv_width,
                &mut scores,
                seq_len,
                seq_len,
                seq_len,
                head_dim,
                1.0,
                0.0,
                sequences,
                seq_len * query_width,
                seq_len * qkv_width,
                block_size,
            )?;
            gemm_lhs_transposed_batched(
                gpu.context,
                &probabilities.slice(head * sequences * block_size..),
                seq_len,
                &upstream,
                query_width,
                &mut grad_qkv.slice_mut(value_base + base..),
                qkv_width,
                seq_len,
                seq_len,
                head_dim,
                1.0,
                1.0,
                sequences,
                block_size,
                seq_len * query_width,
                seq_len * qkv_width,
            )?;
        }
        gpu.softmax_backward(
            &mut grad_scores,
            &probabilities,
            heads * sequences * seq_len,
            seq_len,
            true,
        )?;
        for head in 0..heads {
            let base = head * head_dim;
            let scores = grad_scores.slice(head * sequences * block_size..);
            gemm_plain_batched(
                gpu.context,
                &scores,
                seq_len,
                &qkv.slice(key_base + base..),
                qkv_width,
                &mut grad_qkv.slice_mut(base..),
                qkv_width,
                seq_len,
                head_dim,
                seq_len,
                scale,
                0.0,
                sequences,
                block_size,
                seq_len * qkv_width,
                seq_len * qkv_width,
            )?;
            gemm_lhs_transposed_batched(
                gpu.context,
                &scores,
                seq_len,
                &qkv.slice(base..),
                qkv_width,
                &mut grad_qkv.slice_mut(key_base + base..),
                qkv_width,
                seq_len,
                seq_len,
                head_dim,
                scale,
                1.0,
                sequences,
                block_size,
                seq_len * qkv_width,
                seq_len * qkv_width,
            )?;
        }
    }
    Ok(grad_qkv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::Layout;
    use crate::cuda_training::cuda_doctor;
    use crate::gpu_transformer::GpuContext;
    use crate::matrix::Matrix;
    use crate::mla::MlaConfig;
    use rand::SeedableRng;
    use std::sync::Arc;

    fn context_or_skip(mixed_precision: bool) -> Option<Arc<GpuContext>> {
        match cuda_doctor(0, 8192) {
            Ok(_) => Some(
                GpuContext::with_precision(0, mixed_precision).expect("the CUDA doctor passed"),
            ),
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
    fn mla_forward_matches_cpu_or_skips_without_device() {
        // d_n + d_r = d_v = 32, a head width the fused kernel takes.
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        let mla = Mla::new(
            &MlaConfig::new(2, 16, 16, 32, 12),
            24,
            16,
            10_000.0,
            &mut rng,
        )
        .unwrap();
        let (sequences, seq_len) = (2, 7);
        let rows = sequences * seq_len;
        let input = Matrix::from_vec(
            rows,
            24,
            (0..rows * 24)
                .map(|i| ((i * 37) % 23) as f32 / 11.0 - 1.0)
                .collect(),
        );
        let layout = Layout {
            seq_len: Some(seq_len),
            valid: None,
        };
        let (host, _) = mla.forward_train(&input, layout).unwrap();

        // FP32 to 1e-4 absolute, BF16 to 3e-2 relative to the largest output.
        for (mixed, tolerance) in [(false, 1e-4), (true, 3e-2)] {
            let Some(context) = context_or_skip(mixed) else {
                return;
            };
            let mut mla = mla.clone();
            for param in mla.params_mut() {
                param.move_to_cuda(&context).unwrap();
            }
            let gpu = Gpu { context: &context };
            let wide = gpu.upload(&input.data).unwrap();
            let mut normed = gpu.act(rows * 24, mixed).unwrap();
            gpu.cast_into(
                &mut normed.destination().as_view_mut(),
                &wide.as_view(),
                rows * 24,
                mixed,
            )
            .unwrap();
            let mut residual = gpu.zeros(rows * 24).unwrap();
            forward(
                &gpu,
                &mla,
                &normed,
                &mut residual,
                None,
                rows,
                seq_len,
                sequences,
                1.0,
                None,
            )
            .unwrap();
            let device = gpu.download(&residual).unwrap();

            let scale = host.data.iter().fold(0f32, |m, v| m.max(v.abs()));
            let bound = if mixed { tolerance * scale } else { tolerance };
            for (index, (a, b)) in device.iter().zip(&host.data).enumerate() {
                assert!(
                    (a - b).abs() <= bound,
                    "mixed {mixed}, [{index}]: {a} on the device vs {b} on the host"
                );
            }
        }
    }

    #[test]
    fn mla_backward_matches_cpu_or_skips_without_device() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(9);
        let fresh = Mla::new(
            &MlaConfig::new(2, 16, 16, 32, 12),
            24,
            16,
            10_000.0,
            &mut rng,
        )
        .unwrap();
        let (sequences, seq_len, d_model, rank) = (2, 7, 24, 12);
        let rows = sequences * seq_len;
        let ramp = |len: usize, step: usize| -> Vec<f32> {
            (0..len)
                .map(|i| ((i * step) % 23) as f32 / 11.0 - 1.0)
                .collect()
        };
        let input = Matrix::from_vec(rows, d_model, ramp(rows * d_model, 37));
        let grad_output = Matrix::from_vec(rows, d_model, ramp(rows * d_model, 13));
        let layout = Layout {
            seq_len: Some(seq_len),
            valid: None,
        };
        let mut host = fresh.clone();
        let (_, cache) = host.forward_train(&input, layout).unwrap();
        let host_grad_input = host.backward(&cache, &grad_output).unwrap();

        // FP32 to 1e-4 of each tensor's largest entry (at least 1e-4
        // absolute), BF16 to 5e-2 of it.
        for (mixed, tolerance) in [(false, 1e-4), (true, 5e-2)] {
            let Some(context) = context_or_skip(mixed) else {
                return;
            };
            let mut mla = fresh.clone();
            // The latent norm stays on the host, like the block norms.
            for linear in mla.linears_mut() {
                for param in linear.params_mut() {
                    param.move_to_cuda(&context).unwrap();
                }
            }
            let gpu = Gpu { context: &context };
            let upload = |values: &Matrix, narrow: bool| {
                let wide = gpu.upload(&values.data).unwrap();
                let mut act = gpu.act(values.data.len(), narrow).unwrap();
                gpu.cast_into(
                    &mut act.destination().as_view_mut(),
                    &wide.as_view(),
                    values.data.len(),
                    narrow,
                )
                .unwrap();
                act
            };
            let normed = upload(&input, mixed);
            let mut residual = gpu.zeros(rows * d_model).unwrap();
            let device_cache = forward(
                &gpu,
                &mla,
                &normed,
                &mut residual,
                None,
                rows,
                seq_len,
                sequences,
                1.0,
                None,
            )
            .unwrap();
            let grad = upload(&grad_output, device_cache.merged.is_narrow());
            let mut grad_norm = gpu.zeros(rank).unwrap();
            let grad_input = backward(
                &gpu,
                &mut mla,
                &device_cache,
                &normed,
                &grad,
                &mut grad_norm.slice_mut(..),
                None,
                rows,
                seq_len,
                sequences,
            )
            .unwrap();

            let check = |name: &str, device: &[f32], host: &[f32]| {
                assert_eq!(device.len(), host.len(), "{name}");
                let scale = host.iter().fold(1f32, |m, v| m.max(v.abs()));
                for (index, (a, b)) in device.iter().zip(host).enumerate() {
                    assert!(
                        (a - b).abs() <= tolerance * scale,
                        "mixed {mixed}, {name}[{index}]: {a} on the device vs {b} on the host"
                    );
                }
            };
            check(
                "input",
                &gpu.download(&grad_input).unwrap(),
                &host_grad_input.data,
            );
            check(
                "latent_norm",
                &gpu.download(&grad_norm).unwrap(),
                &host.latent_norm.weight.grad.data,
            );
            let names = ["query", "down", "rope_key", "key_up", "value_up", "output"];
            let host_linears = host.linears_mut();
            for ((name, device), host) in names.iter().zip(mla.linears_mut()).zip(host_linears) {
                for (device, host) in device.params_mut().into_iter().zip(host.params_mut()) {
                    device.sync_from_device().unwrap();
                    check(name, &device.grad.data, &host.grad.data);
                }
            }
        }
    }
}
