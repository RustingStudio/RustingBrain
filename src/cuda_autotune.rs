//! Per-context cuBLASLt plans for repeated BF16 products with BF16 or FP32 outputs.
use super::{GemmConfig, GpuContext, NetworkError};
use cudarc::{
    cublaslt::sys as lt,
    driver::{DevicePtrMut, sys::CUevent_flags::CU_EVENT_DEFAULT},
};
use std::{collections::HashMap, sync::Mutex};

// Limit the plan cache for jobs with variable batch shapes. Each candidate
// shares one workspace. Tuning temporarily allocates one FP32 output.
const MAX_PLANS: usize = 64;
const MAX_OUTPUT: i64 = 16 * 1024 * 1024;
const WORK: usize = 32 << 20;
type Key = [i32; 11];
#[derive(Default)]
pub(super) struct Plans {
    handle: lt::cublasLtHandle_t,
    work: Option<cudarc::driver::CudaSlice<u8>>,
    choices: HashMap<Key, Option<Plan>>,
}
// The enclosing context serializes all access with a mutex. Descriptors
// retain no matrix pointers, and the handle belongs to this device.
unsafe impl Send for Plans {}
impl Drop for Plans {
    fn drop(&mut self) {
        self.choices.clear();
        if !self.handle.is_null() {
            unsafe {
                lt::cublasLtDestroy(self.handle);
            }
        }
    }
}

#[derive(Default)]
struct Plan {
    op: lt::cublasLtMatmulDesc_t,
    layout: [lt::cublasLtMatrixLayout_t; 3],
    pref: lt::cublasLtMatmulPreference_t,
    algo: Option<lt::cublasLtMatmulAlgo_t>,
}
impl Drop for Plan {
    fn drop(&mut self) {
        unsafe {
            for &l in &self.layout {
                if !l.is_null() {
                    lt::cublasLtMatrixLayoutDestroy(l);
                }
            }
            if !self.op.is_null() {
                lt::cublasLtMatmulDescDestroy(self.op);
            }
            if !self.pref.is_null() {
                lt::cublasLtMatmulPreferenceDestroy(self.pref);
            }
        }
    }
}

fn ok(status: lt::cublasStatus_t) -> Option<()> {
    (status == lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS).then_some(())
}
impl Plan {
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch(
        &self,
        ctx: &GpuContext,
        handle: lt::cublasLtHandle_t,
        work: u64,
        g: &GemmConfig<f32>,
        a: u64,
        b: u64,
        c: u64,
        d: u64,
    ) -> lt::cublasStatus_t {
        let [la, lb, lc] = self.layout;
        unsafe {
            lt::cublasLtMatmul(
                handle,
                self.op,
                (&g.alpha as *const f32).cast(),
                a as _,
                la,
                b as _,
                lb,
                (&g.beta as *const f32).cast(),
                c as _,
                lc,
                d as _,
                lc,
                self.algo.as_ref().unwrap(),
                work as _,
                WORK,
                ctx.stream.cu_stream().cast(),
            )
        }
    }
    #[allow(clippy::too_many_arguments)]
    unsafe fn tune(
        ctx: &GpuContext,
        handle: lt::cublasLtHandle_t,
        work: u64,
        g: &GemmConfig<f32>,
        a: u64,
        b: u64,
        source: Option<u64>,
        bf16_out: bool,
    ) -> Option<Self> {
        use lt::{cublasLtMatmulDescAttributes_t::*, cudaDataType_t::*};
        let mut p = Self::default();
        let (m, n, k) = (g.m as u64, g.n as u64, g.k as u64);
        unsafe {
            ok(lt::cublasLtMatmulDescCreate(
                &mut p.op,
                lt::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                CUDA_R_32F,
            ))?;
            for (attr, t) in [
                (CUBLASLT_MATMUL_DESC_TRANSA, g.transa as i32),
                (CUBLASLT_MATMUL_DESC_TRANSB, g.transb as i32),
            ] {
                ok(lt::cublasLtMatmulDescSetAttribute(
                    p.op,
                    attr,
                    (&t as *const i32).cast(),
                    size_of_val(&t),
                ))?;
            }
            for (i, (r, c, ld, t, ty)) in [
                (m, k, g.lda, g.transa as i32, CUDA_R_16BF),
                (k, n, g.ldb, g.transb as i32, CUDA_R_16BF),
                (
                    m,
                    n,
                    g.ldc,
                    0,
                    if bf16_out { CUDA_R_16BF } else { CUDA_R_32F },
                ),
            ]
            .into_iter()
            .enumerate()
            {
                let (r, c) = if t == 0 { (r, c) } else { (c, r) };
                ok(lt::cublasLtMatrixLayoutCreate(
                    &mut p.layout[i],
                    ty,
                    r,
                    c,
                    ld as i64,
                ))?;
            }
            ok(lt::cublasLtMatmulPreferenceCreate(&mut p.pref))?;
            let bytes = WORK as u64;
            ok(lt::cublasLtMatmulPreferenceSetAttribute(
                p.pref,
                lt::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                (&bytes as *const u64).cast(),
                8,
            ))?;
            let [la, lb, lc] = p.layout;
            let mut candidates =
                [std::mem::MaybeUninit::<lt::cublasLtMatmulHeuristicResult_t>::uninit(); 32];
            let mut count = 0;
            ok(lt::cublasLtMatmulAlgoGetHeuristic(
                handle,
                p.op,
                la,
                lb,
                lc,
                lc,
                p.pref,
                32,
                candidates.as_mut_ptr().cast(),
                &mut count,
            ))?;
            // Never time a candidate on the caller's output: beta can be
            // nonzero when accumulating gradients or residuals.
            let mut scratch = ctx
                .stream
                .alloc_zeros::<f32>(m as usize * n as usize)
                .ok()?;
            let (dst, _guard) = scratch.device_ptr_mut(&ctx.stream);
            let mut best = f32::INFINITY;
            let mut selected = None;
            for h in candidates.iter().take(count as usize) {
                let h = h.assume_init_ref();
                if ok(h.state).is_none() || h.workspaceSize > WORK {
                    continue;
                }
                p.algo = Some(h.algo);
                if ok(p.launch(ctx, handle, work, g, a, b, source.unwrap_or(dst), dst)).is_none() {
                    continue;
                }
                let start = ctx.stream.record_event(Some(CU_EVENT_DEFAULT)).ok()?;
                for _ in 0..4 {
                    ok(p.launch(ctx, handle, work, g, a, b, source.unwrap_or(dst), dst))?;
                }
                let end = ctx.stream.record_event(Some(CU_EVENT_DEFAULT)).ok()?;
                let time = start.elapsed_ms(&end).ok()?;
                if time < best {
                    best = time;
                    selected = p.algo;
                }
            }
            p.algo = Some(selected?);
        }
        Some(p)
    }
}

pub(super) fn enabled() -> Option<Mutex<Plans>> {
    (std::env::var("RB_CUDA_AUTOTUNE").as_deref() == Ok("1")).then(Default::default)
}

// Caller guarantees the same device spans and stream ordering as act_dispatch.
pub(super) unsafe fn run(
    ctx: &GpuContext,
    g: &GemmConfig<f32>,
    a: u64,
    b: u64,
    c: u64,
    d: u64,
    bf16_out: bool,
) -> Result<bool, NetworkError> {
    let Some(cache) = &ctx.autotune else {
        return Ok(false);
    };
    // Small standalone products rarely amortize Lt dispatch. An out-of-place
    // SGD product also eliminates a bandwidth-bound optimizer launch.
    if (c == d && i128::from(g.m) * i128::from(g.n) * i128::from(g.k) < 90_000_000)
        || g.m < 256
        || g.n < 256
        || g.k < 256
        || g.ldc != g.m
        || (a | b | c | d) & 255 != 0
        || g.m as i64 * g.n as i64 > MAX_OUTPUT
    {
        return Ok(false);
    }
    let key = [
        g.transa as i32,
        g.transb as i32,
        g.m,
        g.n,
        g.k,
        g.lda,
        g.ldb,
        g.ldc,
        i32::from(g.beta != 0.0),
        i32::from(c != d),
        i32::from(bf16_out),
    ];
    let mut plans = cache
        .lock()
        .map_err(|_| NetworkError::Cuda("autotune cache poisoned".into()))?;
    unsafe {
        if plans.handle.is_null() {
            let mut handle = std::ptr::null_mut();
            if ok(lt::cublasLtCreate(&mut handle)).is_none() {
                return Ok(false);
            }
            plans.handle = handle;
        }
        let handle = plans.handle;
        if !plans.choices.contains_key(&key) && plans.choices.len() >= MAX_PLANS {
            return Ok(false);
        }
        let Plans { choices, work, .. } = &mut *plans;
        if work.is_none() {
            *work = ctx.stream.alloc::<u8>(WORK).ok();
        }
        let Some(buf) = work else { return Ok(false) };
        let (work, _guard) = buf.device_ptr_mut(&ctx.stream);
        let Some(plan) = choices.entry(key).or_insert_with(|| {
            Plan::tune(ctx, handle, work, g, a, b, (c != d).then_some(c), bf16_out)
        }) else {
            return Ok(false);
        };
        let status = plan.launch(ctx, handle, work, g, a, b, c, d);
        if ok(status).is_none() {
            return Err(NetworkError::Cuda(format!("tuned BF16 matmul: {status:?}")));
        }
    }
    Ok(true)
}
