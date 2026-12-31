//! Experimental projection FP8 training on the 5060 Ti. Scratch, plans and
//! dynamic scales belong to one worker and never alias another context.
use super::*;
use cudarc::cublaslt::sys as lt;

use std::{cell::RefCell, collections::HashMap, mem::size_of_val, ptr::null_mut};
// Limit conversion and launch overhead for the shortest groups.
// Keep small fragments in ordinary mixed precision.
pub(super) const MIN_ROWS: usize = 512;
// Compact storage and paired gradients avoid the large FP32 scratch
// allocation even when a group falls below the usual 512-row cutoff.
fn min_rows(mode: &str) -> usize {
    if mode == "compact" { 128 } else { MIN_ROWS }
}
const INITIAL: usize = 2048 * 7936;
const CAP: usize = 8192 * 10240;
const WORK: usize = 16 << 20;
const PACK: &str = r#"
extern "C" __global__ void peak8(const unsigned short *a,const unsigned short *b,
    unsigned *peaks,int na,int nb,int skip_a,float* scales,const float* saved,const unsigned* known,int slot){
 // Restore the immutable weight scale on the stream alongside B's scan.
 if(skip_a && !blockIdx.x && !threadIdx.x)scales[0]=saved[0];
 int y=blockIdx.y+skip_a;
 // For dW the activation is A. For forward and dX it is B.
 if(y==slot){
   if(!blockIdx.x&&!threadIdx.x)peaks[y]=*known;
   return;
 }
 const uint4* src=(const uint4*)(y?b:a);
 int n=(y?nb:na)/8;
 unsigned val=0;
 for(int i=blockIdx.x*256+threadIdx.x;i<n;i+=gridDim.x*256){
   uint4 x=src[i];
   unsigned w[4]={x.x,x.y,x.z,x.w};
   #pragma unroll
   for(int j=0;j<4;j++)val=max(val,max(w[j]&32767u,(w[j]>>16)&32767u));
 }
 val=__reduce_max_sync(0xffffffff,val);
 if(!(threadIdx.x&31))atomicMax(peaks+y,val);
}
__device__ __forceinline__ unsigned short round8(unsigned short a,unsigned short b,float inv){
 float x=__uint_as_float(((unsigned)a)<<16)*inv;
 float y=__uint_as_float(((unsigned)b)<<16)*inv;
 unsigned short q;
 asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(q) : "f"(y),"f"(x));
 return q;
}
// Tiled transpose of any projection operand. For dY also emit its
// plain layout in the same pass. Only transposed storage rounds the
// length up to 32. Padding is zero and never enters amax or the model.
extern "C" __global__ void pack_transpose8(const unsigned short* src, unsigned short* plain,
 unsigned short* transposed, const unsigned* peaks, float* scales, unsigned* history,
 int rows, int cols,int side,int both){
 unsigned raw=peaks[side];
 float amax=__uint_as_float(raw<<16);
 float scale=raw>=32640u?__uint_as_float(0x7fc00000u):fmaxf(amax*(1.f/448.f),1e-30f);
 if(blockIdx.x==0&&threadIdx.x==0){ scales[side]=scale; atomicMax(history+side,raw); }
 // Each lane converts a 4x4 block, then transposes its bytes with
 // register permutes. The padded shared stride reduces bank conflicts.
 // Every width is a multiple of 64. Inactive rows participate
 // in the shared-memory transpose so all dW tail bytes are defined.
 __shared__ unsigned tile[64][17];
 int tx=threadIdx.x&15, ty=threadIdx.x>>4;
 int r=blockIdx.x/(cols/64)*64, c=blockIdx.x%(cols/64)*64;
 unsigned v[4];
 #pragma unroll
 for(int j=0;j<4;j++){
    int index=((r+ty*4+j)*cols+c)/4+tx;
    if(r+ty*4+j>=rows){v[j]=0;continue;}
    uint2 x=((const uint2*)src)[index];
    v[j]=round8(x.x,x.x>>16,1.f/scale)|((unsigned)round8(x.y,x.y>>16,1.f/scale)<<16);
    if(both)((unsigned*)plain)[index]=v[j];
 }
 #pragma unroll
 for(int j=0;j<4;j++){
    unsigned lo=__byte_perm(v[0],v[1],(j+4)*16+j);
    unsigned hi=__byte_perm(v[2],v[3],(j+4)*16+j);
    tile[tx*4+j][ty]=__byte_perm(lo,hi,0x5410);
 }
 __syncthreads();
 int stride=(rows+31)&~31;
 if(r+tx*4>=stride)return;
 #pragma unroll
 for(int j=0;j<4;j++)
   ((unsigned*)transposed)[((c+ty*4+j)*stride+r)/4+tx]=tile[ty*4+j][tx];
}
// A and B have independent current tensor scales. The last two slots
// retain high-water observations across the entire run for the audit.
extern "C" __global__ void pack8(const unsigned short* src,unsigned short* dst,
 const unsigned* peaks,float* scales,unsigned* history,int side,int rows,int cols){
 unsigned raw=peaks[side];
 float amax=__uint_as_float(raw<<16);
 float scale=raw>=32640u?__uint_as_float(0x7fc00000u):fmaxf(amax*(1.f/448.f),1e-30f);
 float inv=1.f/scale;
 int i=blockIdx.x*256+threadIdx.x;
 if(i==0){ scales[side]=scale; atomicMax(history+side,raw); }
   if(i>=rows*cols/8)return;
   uint4 x=((const uint4*)src)[i];
   ushort4 q=make_ushort4(round8(x.x,x.x>>16,inv),round8(x.y,x.y>>16,inv),
       round8(x.z,x.z>>16,inv),round8(x.w,x.w>>16,inv));
   ((ushort4*)dst)[i]=q;
}
"#;

fn ok(status: lt::cublasStatus_t, op: &str) -> Result<(), NetworkError> {
    if status == lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(NetworkError::Cuda(format!("FP8 {op}: {status:?}")))
    }
}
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
impl Plan {
    fn new(
        handle: lt::cublasLtHandle_t,
        m: usize,
        n: usize,
        k: usize,
        base: u64,
        narrow: bool,
    ) -> Result<Self, NetworkError> {
        use lt::{cublasLtMatmulDescAttributes_t::*, cudaDataType_t::*};
        let mut p = Self {
            op: null_mut(),
            layout: [null_mut(); 3],
            pref: null_mut(),
            algo: None,
        };
        // Descriptor lifetimes are tied to the owner, including the two device
        // scale pointers. cuBLASLt reads those pointers on the same stream.
        unsafe {
            ok(
                lt::cublasLtMatmulDescCreate(
                    &mut p.op,
                    lt::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    CUDA_R_32F,
                ),
                "description",
            )?;
            let t = 1i32;
            ok(
                lt::cublasLtMatmulDescSetAttribute(
                    p.op,
                    CUBLASLT_MATMUL_DESC_TRANSA,
                    (&t as *const i32).cast(),
                    size_of_val(&t),
                ),
                "transpose",
            )?;
            let fast = 0i8;
            ok(
                lt::cublasLtMatmulDescSetAttribute(
                    p.op,
                    CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                    (&fast as *const i8).cast(),
                    1,
                ),
                "FP32 accumulation",
            )?;
            for (attr, v) in [
                (CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, base),
                (CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, base + 4),
            ] {
                ok(
                    lt::cublasLtMatmulDescSetAttribute(p.op, attr, (&v as *const u64).cast(), 8),
                    "scale",
                )?;
            }
            for (i, (r, c, ty)) in [
                (k, m, CUDA_R_8F_E4M3),
                (k, n, CUDA_R_8F_E4M3),
                (m, n, if narrow { CUDA_R_16BF } else { CUDA_R_32F }),
            ]
            .into_iter()
            .enumerate()
            {
                ok(
                    lt::cublasLtMatrixLayoutCreate(
                        &mut p.layout[i],
                        ty,
                        r as u64,
                        c as u64,
                        r as i64,
                    ),
                    "layout",
                )?;
            }
            ok(
                lt::cublasLtMatmulPreferenceCreate(&mut p.pref),
                "preference",
            )?;
            // On SM 12.0 the heuristic often splits the long FFN reduction
            // across CTAs. A workspace-free plan avoids the extra partial
            // products and reduction pass. Keep the original search as a
            // fallback for shapes or library versions requiring scratch.
            let [a, b, c] = p.layout;
            for bytes in [0_u64, WORK as u64] {
                ok(
                    lt::cublasLtMatmulPreferenceSetAttribute(
                        p.pref,
                        lt::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                        (&bytes as *const u64).cast(),
                        size_of_val(&bytes),
                    ),
                    "workspace",
                )?;
                let mut h = std::mem::MaybeUninit::uninit();
                let mut count = 0;
                let status = lt::cublasLtMatmulAlgoGetHeuristic(
                    handle,
                    p.op,
                    a,
                    b,
                    c,
                    c,
                    p.pref,
                    1,
                    h.as_mut_ptr(),
                    &mut count,
                );
                if bytes == 0 && status == lt::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED {
                    continue;
                }
                ok(status, "algorithm")?;
                if count != 1 {
                    continue;
                }
                let h = h.assume_init();
                if bytes == 0 && h.state != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                    continue;
                }
                ok(h.state, "selected kernel")?;
                p.algo = Some(h.algo);
                break;
            }
            if p.algo.is_none() {
                return Err(NetworkError::Cuda(format!(
                    "no native FP8 kernel for {m}x{n}x{k}"
                )));
            }
        }
        Ok(p)
    }
}
struct Engine {
    handle: lt::cublasLtHandle_t,
    plans: HashMap<(usize, usize, usize, bool), Plan>,
    peak: CudaFunction,
    pack: CudaFunction,
    pack_transpose: CudaFunction,
    qt: CudaSlice<u8>,
    pairs: usize,
    stream: Arc<CudaStream>,
    qa: CudaSlice<u8>,
    qb: CudaSlice<u8>,
    scales: CudaSlice<f32>,
    peaks: CudaSlice<u32>,
    next_peak: usize,
    history: CudaSlice<u32>,
    work: CudaSlice<u8>,
    counts: [usize; 3],
}
impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        if let Ok(v) = self.stream.clone_dtoh(&self.history) {
            eprintln!(
                "fp8_native_e4m3 fwd={} dx={} dw={} peak_A={} peak_B={} layouts={} fused_pairs={}",
                self.counts[0],
                self.counts[1],
                self.counts[2],
                f32::from_bits(v[0] << 16),
                f32::from_bits(v[1] << 16),
                self.plans.len(),
                self.pairs
            );
        }
        self.plans.clear();
        unsafe {
            lt::cublasLtDestroy(self.handle);
        }
    }
}
impl Engine {
    fn new(ctx: &GpuContext) -> Result<Self, NetworkError> {
        let stream = ctx.stream.clone();
        let dev = stream.context();
        if dev.compute_capability().map_err(cuda_err("architecture"))? != (12, 0) {
            return Err(NetworkError::Cuda(
                "this FP8 benchmark requires SM 120".into(),
            ));
        }
        let ptx = cudarc::nvrtc::compile_ptx_with_opts(
            PACK,
            cudarc::nvrtc::CompileOptions {
                arch: Some("compute_120"),
                ..Default::default()
            },
        )
        .map_err(|e| NetworkError::Cuda(format!("FP8 pack kernel: {e:?}")))?;
        let module = dev.load_module(ptx).map_err(cuda_err("FP8 module"))?;
        let peak = module
            .load_function("peak8")
            .map_err(cuda_err("FP8 peak"))?;
        let pack = module
            .load_function("pack8")
            .map_err(cuda_err("FP8 pack"))?;
        let qa = stream.alloc_zeros(INITIAL).map_err(cuda_err("FP8 A"))?;
        let qb = stream.alloc_zeros(INITIAL).map_err(cuda_err("FP8 B"))?;
        let work = stream
            .alloc_zeros(WORK)
            .map_err(cuda_err("FP8 workspace"))?;
        let scales = stream.alloc_zeros(2).map_err(cuda_err("FP8 scales"))?;
        let peaks = stream.alloc_zeros(128).map_err(cuda_err("FP8 peaks"))?;
        let history = stream.alloc_zeros(2).map_err(cuda_err("FP8 history"))?;
        let mut handle = null_mut();
        unsafe {
            ok(lt::cublasLtCreate(&mut handle), "handle")?;
        }
        Ok(Self {
            handle,
            plans: HashMap::new(),
            stream: stream.clone(),
            peak,
            pack,
            pack_transpose: module
                .load_function("pack_transpose8")
                .map_err(cuda_err("FP8 dual pack"))?,
            qt: stream
                .alloc_zeros(INITIAL)
                .map_err(cuda_err("FP8 transpose"))?,
            pairs: 0,
            qa,
            qb,
            work,
            scales,
            peaks,
            next_peak: 0,
            history,
            counts: [0; 3],
        })
    }
    fn prepare(
        &mut self,
        shape: (usize, usize, usize),
        a: &CudaView<'_, u8>,
        b: &CudaView<'_, u8>,
        kind: usize,
        pair: bool,
        known: Option<&CudaSlice<u32>>,
    ) -> Result<Option<Arc<CudaSlice<u8>>>, NetworkError> {
        let (m, n, k) = shape;
        let reuse = pair && kind == 2;
        let stream = &self.stream;
        let (addr, _guard) = a.device_ptr(stream);
        let cached = if kind < 2 {
            fp8_weights::find(addr, kind)
        } else {
            None
        };
        let skip_a = cached.is_some();
        let peak_time = fp8_profile::time(stream, "amax");
        // Each product needs fresh amax counters. Clear a page at a time,
        // ordered on the same stream after the last pack that read it.
        if self.next_peak == self.peaks.len() {
            stream
                .memset_zeros(&mut self.peaks)
                .map_err(cuda_err("clear amax"))?;
            self.next_peak = 0;
        }
        let start = self.next_peak;
        self.next_peak += 2;
        let mut peaks = self.peaks.slice_mut(start..start + 2);
        let na = m * k;
        let nb = n * k;
        // The dW reduction dimension is the (possibly ragged) token
        // count. Both transposes have the same aligned pitch. The dX
        // call creates the second one up front when pairing products.
        let pitch = if kind == 2 { k.next_multiple_of(32) } else { k };
        if m * pitch > self.qa.len() {
            self.qa = stream
                .alloc_zeros(m * pitch)
                .map_err(cuda_err("grow FP8 A"))?;
        }
        if !reuse && n * pitch > self.qb.len() {
            self.qb = stream
                .alloc_zeros(n * pitch)
                .map_err(cuda_err("grow FP8 B"))?;
        }
        let transpose_len = n.next_multiple_of(32) * k;
        if pair && kind == 1 && transpose_len > self.qt.len() {
            self.qt = stream
                .alloc_zeros(transpose_len)
                .map_err(cuda_err("grow FP8 transpose"))?;
        }
        // All lengths and strides were validated by run(). No host scalar readback
        // occurs between the amax reductions, conversion and matrix product.
        unsafe {
            // Only a cached launch uses the last argument. Otherwise
            // pass the disjoint B slot, which the scan never reads.
            let (mut weight_scale, other_scale) = self.scales.split_at_mut(1);
            let saved = cached
                .as_ref()
                .map_or_else(|| other_scale.slice(..), |p| p.scale.slice(..));
            let slot = if known.is_none() {
                -1i32
            } else {
                i32::from(kind != 2)
            };
            // A cached weight needs only a scale restore. For paired dW
            // the transposed gradient and its scale are already resident.
            let tiny = known.is_some() && (reuse || skip_a);
            let mut launch = stream.launch_builder(&self.peak);
            let na = na as i32;
            let nb = nb as i32;
            let skip = i32::from(skip_a);
            launch
                .arg(a)
                .arg(b)
                .arg(&mut peaks)
                .arg(&na)
                .arg(&nb)
                .arg(&skip)
                .arg(&mut weight_scale)
                .arg(&saved);
            if let Some(peak) = known {
                launch.arg(peak);
            } else {
                launch.arg(&0u64);
            }
            launch
                .arg(&slot)
                .launch(LaunchConfig {
                    grid_dim: (
                        if tiny { 1 } else { 256 },
                        if reuse || skip_a { 1 } else { 2 },
                        1,
                    ),
                    block_dim: (if tiny { 32 } else { 256 }, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(cuda_err("amax"))?;
            drop(peak_time);
            let peaks = peaks.slice(..);
            for (src, out, r, c, tr, side) in [
                (
                    a,
                    &mut self.qa,
                    if kind == 0 { m } else { k },
                    if kind == 0 { k } else { m },
                    kind != 0,
                    0i32,
                ),
                (
                    b,
                    &mut self.qb,
                    if kind == 2 { k } else { n },
                    if kind == 2 { n } else { k },
                    kind == 2,
                    1i32,
                ),
            ] {
                if side == 0 && skip_a {
                    continue;
                }
                if side == 1 && reuse {
                    // This call follows dX on the same stream. A was just
                    // repacked, but B's scale and transpose are still live.
                    continue;
                }
                let _timer = fp8_profile::time(
                    stream,
                    if pair && side == 1 && kind == 1 {
                        "pack_dy"
                    } else if side == 0 && kind == 0 {
                        "pack_weights"
                    } else if side == 0 && kind == 1 {
                        "pack_weights_t"
                    } else if tr {
                        "pack_transpose"
                    } else {
                        "pack_linear"
                    },
                );
                let both = pair && side == 1 && kind == 1;
                if tr || both {
                    // For a transpose-only call the kernel never touches plain.
                    // Give it the unused scratch buffer, not an alias of out.
                    let (plain, transposed) = if both {
                        (out, &mut self.qt)
                    } else {
                        (&mut self.qt, out)
                    };
                    stream
                        .launch_builder(&self.pack_transpose)
                        .arg(src)
                        .arg(plain)
                        .arg(transposed)
                        .arg(&peaks)
                        .arg(&mut self.scales)
                        .arg(&mut self.history)
                        .arg(&(r as i32))
                        .arg(&(c as i32))
                        .arg(&side)
                        .arg(&i32::from(both))
                        .launch(LaunchConfig {
                            grid_dim: ((r.div_ceil(64) * (c / 64)) as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                        .map_err(cuda_err("FP8 dual layout"))?;
                    continue;
                }
                let blocks = (r * c).div_ceil(2048);
                stream
                    .launch_builder(&self.pack)
                    .arg(src)
                    .arg(out)
                    .arg(&peaks)
                    .arg(&mut self.scales)
                    .arg(&mut self.history)
                    .arg(&side)
                    .arg(&(r as i32))
                    .arg(&(c as i32))
                    .launch(LaunchConfig {
                        grid_dim: (blocks as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .map_err(cuda_err("pack E4M3"))?;
            }
        }
        if kind < 2 && !skip_a {
            fp8_weights::save(addr, kind, stream, &self.qa, na, &self.scales)?;
        }
        Ok(cached.map(|p| p.data))
    }
    #[allow(clippy::too_many_arguments)]
    fn matmul(
        &mut self,
        shape: (usize, usize, usize),
        dst: u64,
        alpha: f32,
        beta: f32,
        kind: usize,
        transpose_offset: Option<usize>,
        cached: Option<&CudaSlice<u8>>,
        narrow: bool,
    ) -> Result<(), NetworkError> {
        let (m, n, k) = shape;
        let k = if kind == 2 { k.next_multiple_of(32) } else { k };
        let stream = &self.stream;
        let source = if transpose_offset.is_some() {
            &self.qt
        } else {
            &self.qb
        };
        let offset = transpose_offset.unwrap_or_default();
        let a = cached.unwrap_or(&self.qa);
        if offset + n * k > source.len() || m * k > a.len() {
            return Err(NetworkError::Cuda("FP8 operand bounds".into()));
        }
        unsafe {
            let (base, _gs) = self.scales.device_ptr(stream);
            if let std::collections::hash_map::Entry::Vacant(slot) =
                self.plans.entry((m, n, k, narrow))
            {
                slot.insert(Plan::new(self.handle, m, n, k, base, narrow)?);
            }
            let plan = &self.plans[&(m, n, k, narrow)];
            let [la, lb, lc] = plan.layout;
            let _timer = fp8_profile::time(stream, ["fwd", "dx", "dw"][kind]);
            let (pa, _ga) = a.device_ptr(stream);
            let (pb, _gb) = source.device_ptr(stream);
            let (work, _gw) = self.work.device_ptr_mut(stream);
            ok(
                lt::cublasLtMatmul(
                    self.handle,
                    plan.op,
                    (&alpha as *const f32).cast(),
                    pa as _,
                    la,
                    (pb + offset as u64) as _,
                    lb,
                    (&beta as *const f32).cast(),
                    dst as _,
                    lc,
                    dst as _,
                    lc,
                    plan.algo.as_ref().unwrap(),
                    work as _,
                    WORK,
                    stream.cu_stream().cast(),
                ),
                "E4M3 tensor product",
            )?;
        }
        fp8_profile::product(
            if narrow { "fp8_bf16_out" } else { "fp8" },
            [m, n, k],
            1,
            1,
            if narrow { 2 } else { 4 },
            beta != 0.0,
        );
        self.counts[kind] += 1;
        Ok(())
    }
}
thread_local! {static ENGINE:RefCell<Option<Engine>>=const{RefCell::new(None)};}
static MODE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
/// Opt a dedicated, single-GPU Spark process into E4M3. Other executables
/// ignore SPARK_FP8, even when they happen to have matching layer widths.
pub fn enable(mode: &str) -> Result<(), NetworkError> {
    if !matches!(
        mode,
        "all" | "gate" | "down" | "backward" | "wide" | "wgrad" | "compact"
    ) {
        return Err(NetworkError::InvalidConfig(
            "unknown FP8 projection mode".into(),
        ));
    }
    if MODE.get_or_init(|| mode.to_owned()) != mode {
        return Err(NetworkError::InvalidConfig(
            "cannot change FP8 mode in process".into(),
        ));
    }
    Ok(())
}
thread_local! { static DISABLED:std::cell::Cell<bool>=const{std::cell::Cell::new(false)}; }
/// Evaluate different training paths with the same original mixed kernels.
/// The override is local to this thread and nests across validation calls.
pub fn with_disabled<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            DISABLED.set(self.0);
        }
    }
    let _restore = Restore(DISABLED.replace(true));
    f()
}
pub(crate) fn mode() -> Option<&'static str> {
    let mode = MODE.get()?;
    (!DISABLED.get()).then_some(mode.as_str())
}

// Benchmarked dense SwiGLU layouts. Match the complete (model, FFN)
// pair so adding a width does not silently opt unrelated layers into FP8.
fn compact_shape(inner: usize, width: usize) -> bool {
    matches!(
        (inner, width),
        (1280, 3968) | (1536, 5120) | (2048, 4608) | (2560, 3840)
    )
}

fn model_width(cols: usize) -> bool {
    matches!(cols, 1280 | 1536 | 2048 | 2560)
}

pub(crate) fn gqa_shape(cols: usize, units: usize) -> bool {
    model_width(cols) && units == cols + cols / 2
}

/// Only the two large intermediate tensors inside SwiGLU opt into
/// BF16 storage. The residual, input gradient and weight gradients stay FP32.
pub(crate) fn compact_ffn(ctx: &GpuContext, rows: usize, inner: usize, width: usize) -> bool {
    mode() == Some("compact")
        && ctx.mixed_precision
        && !ctx.half_accumulate
        && compact_shape(inner, width)
        && (min_rows("compact")..=8192).contains(&rows)
}

/// Keep the shared dY transpose local to one projection. Each parameter
/// claims its own gradient beta. The stacked GDN QKV projection also
/// adds into a live input gradient from the gate and decay projections.
#[allow(clippy::too_many_arguments)]
pub(crate) fn backward_pair<T: crate::gpu_model::GateValue>(
    ctx: &GpuContext,
    weights: &CudaView<'_, u8>,
    x: &CudaView<'_, u8>,
    dy: &CudaView<'_, u8>,
    [x_peak, dy_peak]: [Option<&CudaSlice<u32>>; 2],
    dx: &mut impl DevicePtrMut<T>,
    parts: &mut [&mut DeviceParam],
    rows: usize,
    dx_beta: f32,
) -> Result<bool, NetworkError> {
    let Some(mode) = mode() else { return Ok(false) };
    let wider = matches!(mode, "wide" | "wgrad" | "compact");
    let (cols, units) = match parts {
        [output] if wider && model_width(output.cols()) && output.rows() == output.cols() => {
            (output.cols(), output.rows())
        }
        [q, k, v]
            if mode == "compact"
                && model_width(q.cols())
                && q.cols() == q.rows()
                && k.cols() == q.cols()
                && v.cols() == q.cols()
                && k.rows() == q.cols() / 4
                && v.rows() == k.rows() =>
        {
            (q.cols(), q.rows() + k.rows() + v.rows())
        }
        [q, k, v]
            if wider
                && matches!(q.cols(), 1280 | 2048)
                && q.rows() == q.cols() / 2
                && k.cols() == q.cols()
                && v.cols() == q.cols()
                && k.rows() == q.rows()
                && v.rows() == q.cols() =>
        {
            (q.cols(), 2 * q.cols())
        }
        [down] if compact_shape(down.rows(), down.cols()) && mode != "gate" => {
            (down.cols(), down.rows())
        }
        [gate, up]
            if compact_shape(gate.cols(), gate.rows())
                && gate.rows() == up.rows()
                && gate.cols() == up.cols()
                && mode != "down" =>
        {
            (gate.cols(), 2 * gate.rows())
        }
        _ => return Ok(false),
    };
    if !ctx.mixed_precision
        || ctx.half_accumulate
        || (T::NARROW
            && (mode != "compact"
                || !(compact_shape(units, cols)
                    || (units == cols && matches!(cols, 1536 | 2048 | 2560)))
                || dx_beta != 0.0))
        || !(min_rows(mode)..=8192).contains(&rows)
        || parts.iter().any(|p| p.is_frozen())
        || weights.len() != units * cols * 2
        || x.len() != rows * cols * 2
        || dy.len() != rows * units * 2
        || dx.num_bytes() != rows * cols * std::mem::size_of::<T>()
    {
        return Ok(false);
    }
    let (px, _x) = x.device_ptr(&ctx.stream);
    let (pw, _w) = weights.device_ptr(&ctx.stream);
    let (py, _y) = dy.device_ptr(&ctx.stream);
    let (dst, _dx) = dx.device_ptr_mut(&ctx.stream);
    if (px | pw | py | dst) & 15 != 0 {
        return Ok(false);
    }
    ENGINE.with(|state| {
        let mut state = state.borrow_mut();
        if state.is_none() {
            *state = Some(Engine::new(ctx)?);
        }
        let engine = state.as_mut().unwrap();
        if !Arc::ptr_eq(&ctx.stream, &engine.stream) {
            return Err(NetworkError::Cuda("FP8 context changed".into()));
        }
        let packed = engine.prepare((cols, rows, units), weights, dy, 1, true, dy_peak)?;
        engine.matmul(
            (cols, rows, units),
            dst,
            1.,
            dx_beta,
            1,
            None,
            packed.as_deref(),
            T::NARROW,
        )?;
        engine.prepare((cols, units, rows), x, dy, 2, true, x_peak)?;
        let mut offset = 0;
        for part in parts {
            let count = part.rows();
            let beta = part.grad_beta();
            let grad = part.negated_grad_mut();
            if grad.len() != cols * count {
                return Err(NetworkError::Cuda("FP8 gradient bounds".into()));
            }
            let (addr, _g) = grad.device_ptr_mut(&ctx.stream);
            // Gate and up are consecutive bands of dY transposed. Writing
            // directly avoids a 40 MiB FP32 scratch matrix and two add passes.
            engine.matmul(
                (cols, count, rows),
                addr,
                -1.,
                beta,
                2,
                Some(offset),
                None,
                false,
            )?;
            offset += count * rows.next_multiple_of(32);
        }
        engine.pairs += 1;
        Ok(true)
    })
}
/// Residual += down(hidden), with the BF16 peak saved by the activation.
pub(crate) fn project_hidden(
    ctx: &GpuContext,
    weights: &CudaView<'_, u8>,
    hidden: &CudaView<'_, u8>,
    peak: &CudaSlice<u32>,
    out: &mut CudaSlice<f32>,
    rows: usize,
) -> Result<bool, NetworkError> {
    use cublasOperation_t::*;
    if rows == 0 {
        return Ok(false);
    }
    let inner = out.len() / rows;
    let width = hidden.len() / rows / 2;
    if !compact_shape(inner, width) || out.len() != rows * inner || hidden.len() != rows * width * 2
    {
        return Ok(false);
    }
    let conf = GemmConfig {
        transa: CUBLAS_OP_T,
        transb: CUBLAS_OP_N,
        m: inner as i32,
        n: rows as i32,
        k: width as i32,
        lda: width as i32,
        ldb: width as i32,
        ldc: inner as i32,
        alpha: 1.,
        beta: 1.,
    };
    run_with_peak(ctx, &conf, weights, hidden, out, false, Some(peak))
}

pub(super) fn run<T, C: DevicePtrMut<T>>(
    ctx: &GpuContext,
    conf: &GemmConfig<f32>,
    a: &CudaView<'_, u8>,
    b: &CudaView<'_, u8>,
    out: &mut C,
    narrow: bool,
) -> Result<bool, NetworkError> {
    run_with_peak(ctx, conf, a, b, out, narrow, None)
}

fn run_with_peak<T, C: DevicePtrMut<T>>(
    ctx: &GpuContext,
    conf: &GemmConfig<f32>,
    a: &CudaView<'_, u8>,
    b: &CudaView<'_, u8>,
    out: &mut C,
    narrow: bool,
    peak: Option<&CudaSlice<u32>>,
) -> Result<bool, NetworkError> {
    let Some(mode) = mode() else {
        return Ok(false);
    };
    use cublasOperation_t::*;
    let (m, n, k) = (conf.m as usize, conf.n as usize, conf.k as usize);
    let (kind, units, rows, cols, lda, ldb) = match (conf.transa, conf.transb) {
        (CUBLAS_OP_T, CUBLAS_OP_N) => (0, m, n, k, k, k),
        (CUBLAS_OP_N, CUBLAS_OP_N) => (1, k, n, m, m, k),
        (CUBLAS_OP_N, CUBLAS_OP_T) => (2, n, k, m, m, n),
        _ => return Ok(false),
    };
    let gate = units.is_multiple_of(2) && compact_shape(cols, units / 2);
    let down = compact_shape(units, cols);
    let qkv = mode == "compact" && gqa_shape(cols, units);
    let wide = ((model_width(cols) && units == cols)
        || (matches!(cols, 1280 | 2048) && units == 2 * cols))
        && (matches!(mode, "wide" | "compact") || (mode == "wgrad" && kind != 0));
    if narrow
        && !(mode == "compact"
            && conf.beta == 0.0
            && (((gate || qkv) && kind == 0) || (down && kind == 1)))
    {
        return Ok(false);
    }
    if !(gate || down || wide || qkv)
        || !(min_rows(mode)..=8192).contains(&rows)
        || mode == "gate" && !gate
        || mode == "down" && !down
        || mode == "backward" && kind == 0
        || (conf.lda, conf.ldb, conf.ldc) != (lda as i32, ldb as i32, m as i32)
        || a.len() < m * k * 2
        || b.len() < n * k * 2
        || out.num_bytes() < m * n * if narrow { 2 } else { 4 }
        || m * k > CAP
        || n * k > CAP
    {
        return Ok(false);
    }
    let (pa, _a) = a.device_ptr(&ctx.stream);
    let (pb, _b) = b.device_ptr(&ctx.stream);
    let (dst, _out) = out.device_ptr_mut(&ctx.stream);
    if (pa | pb | dst) & 15 != 0 {
        return Ok(false);
    }
    ENGINE.with(|state| {
        let mut state = state.borrow_mut();
        if state.is_none() {
            *state = Some(Engine::new(ctx)?);
        }
        let e = state.as_mut().unwrap();
        if !Arc::ptr_eq(&ctx.stream, &e.stream) {
            return Err(NetworkError::Cuda("FP8 context changed".into()));
        }
        let packed = e.prepare((m, n, k), a, b, kind, false, peak)?;
        e.matmul(
            (m, n, k),
            dst,
            conf.alpha,
            conf.beta,
            kind,
            None,
            packed.as_deref(),
            narrow,
        )?;
        Ok(true)
    })
}

pub fn finish() {
    ENGINE.with(|state| drop(state.borrow_mut().take()));
}

/// Real feed-forward shapes, exact dot references for 257 sampled entries
/// each. Inputs have separate representable scales and asymmetric patterns.
pub fn verify_products() -> Result<(), NetworkError> {
    use cublasOperation_t::*;
    enable("compact")?;
    let ctx = GpuContext::with_precision(0, true)?;
    let stream = &ctx.stream;
    let val = |i: usize, side: usize| -> f32 {
        // Both scales are exactly representable and differ by a factor of 4.
        let x = if i == 0 {
            448.
        } else {
            (((i as u32).wrapping_mul(2654435761 + side as u32 * 12) >> 21) % 15) as f32 - 7.
        };
        x * [0.125, 0.5][side]
    };
    let buf = |n: usize, side: usize| {
        let mut v = Vec::with_capacity(n * 2);
        for i in 0..n {
            v.extend_from_slice(&half::bf16::from_f32(val(i, side)).to_bits().to_ne_bytes());
        }
        stream.clone_htod(&v).map_err(cuda_err("probe input"))
    };
    // At 1056 rows the final 64-row tile is only half full. Exercise
    // both layouts, including the last row, for both projections.
    for (r, units, cols) in [
        (2048, 7936, 1280),
        (2048, 1280, 3968),
        (1056, 7936, 1280),
        (1056, 1280, 3968),
        // Non-multiple of four with a nearly empty last tile, and a
        // nearly full tile. Stale bytes would perturb the dW references.
        (141, 7936, 1280),
        (141, 1280, 3968),
        (141, 2560, 1280),
        (141, 1280, 1280),
        (513, 7936, 1280),
        (513, 1280, 3968),
        (1025, 7936, 1280),
        (1025, 1280, 3968),
        (1535, 7936, 1280),
        (1535, 1280, 3968),
        (1025, 1920, 1280),
        (141, 1920, 1280),
        (1025, 2560, 1280),
        (1025, 1280, 1280),
        // Wider dense candidates including partial last tiles.
        (141, 10240, 1536),
        (141, 1536, 5120),
        (141, 2304, 1536),
        (141, 1536, 1536),
        (1025, 9216, 2048),
        (1025, 2048, 4608),
        (1025, 3072, 2048),
        (141, 2048, 2048),
        (141, 4096, 2048),
        (141, 7680, 2560),
        (141, 2560, 3840),
        (141, 3840, 2560),
        (141, 2560, 2560),
    ] {
        for (kind, (m, n, k)) in [(units, r, cols), (cols, r, units), (cols, units, r)]
            .into_iter()
            .enumerate()
        {
            let conf = GemmConfig {
                m: m as i32,
                n: n as i32,
                k: k as i32,
                alpha: if kind == 2 { -1. } else { 1. },
                beta: if kind == 2 { 1. } else { 0. },
                transa: if kind == 0 { CUBLAS_OP_T } else { CUBLAS_OP_N },
                transb: if kind == 2 { CUBLAS_OP_T } else { CUBLAS_OP_N },
                lda: if kind == 0 { k } else { m } as i32,
                ldb: if kind == 2 { n } else { k } as i32,
                ldc: m as i32,
            };
            let (a, b) = (buf(m * k, 0)?, buf(n * k, 1)?);
            let mut out = stream
                .clone_htod(&vec![1f32; m * n])
                .map_err(cuda_err("probe output"))?;
            assert!(run(
                &ctx,
                &conf,
                &a.slice(..),
                &b.slice(..),
                &mut out,
                false
            )?);
            let got = stream.clone_dtoh(&out).map_err(cuda_err("probe result"))?;
            if kind < 2 && r == 1025 {
                // Force the next call to restore both E4M3 bytes and scale.
                let (addr, _g) = a.device_ptr(stream);
                fp8_weights::probe(addr, kind, || {
                    assert!(run(
                        &ctx,
                        &conf,
                        &a.slice(..),
                        &b.slice(..),
                        &mut out,
                        false
                    )?);
                    ENGINE
                        .with(|state| {
                            let mut state = state.borrow_mut();
                            let e = state.as_mut().unwrap();
                            stream.memset_zeros(&mut e.qa)?;
                            stream.memset_zeros(&mut e.scales)
                        })
                        .map_err(cuda_err("clear probe scratch"))?;
                    stream
                        .memset_zeros(&mut out)
                        .map_err(cuda_err("clear cached product"))?;
                    assert!(run(
                        &ctx,
                        &conf,
                        &a.slice(..),
                        &b.slice(..),
                        &mut out,
                        false
                    )?);
                    let reused = stream.clone_dtoh(&out).map_err(cuda_err("cached probe"))?;
                    assert!(got == reused, "cached FP8 product changed");
                    Ok(())
                })?;
                println!("cached FP8 product={kind} m={m} n={n} k={k} exact");
            }
            if r == 1025
                && (((compact_shape(cols, units / 2) || gqa_shape(cols, units)) && kind == 0)
                    || (compact_shape(units, cols) && kind == 1))
            {
                let mut narrow = stream
                    .alloc_zeros::<half::bf16>(m * n)
                    .map_err(cuda_err("compact output"))?;
                assert!(run(
                    &ctx,
                    &conf,
                    &a.slice(..),
                    &b.slice(..),
                    &mut narrow,
                    true
                )?);
                let rounded = stream
                    .clone_dtoh(&narrow)
                    .map_err(cuda_err("compact product"))?;
                assert!(
                    got.iter()
                        .zip(&rounded)
                        .all(|(&x, &y)| half::bf16::from_f32(x) == y),
                    "compact product differs from rounded FP32"
                );
                println!("compact FP8 product={kind} m={m} n={n} k={k} exact");
            }
            let mut max_err = 0f32;
            for sample in 0..257usize {
                let i = sample * 541 % m;
                let j = sample * 827 % n;
                let dot = (0..k)
                    .map(|p| {
                        val(if kind == 0 { i * k + p } else { p * m + i }, 0)
                            * val(if kind == 2 { p * n + j } else { j * k + p }, 1)
                    })
                    .sum::<f32>();
                let actual = got[j * m + i];
                assert!(actual.is_finite());
                max_err = max_err.max((actual - (conf.alpha * dot + conf.beta)).abs());
            }
            println!("FP8 product={kind} m={m} n={n} k={k} max_error={max_err}");
            assert!(max_err < 0.001, "FP8 product numerical disagreement");
        }
        // Include unequal Q/K/V bands, successive parameter accumulation
        // and a second pass that adds to an already populated input gradient.
        let gdn = model_width(cols) && units == 2 * cols;
        let bands: &[usize] = if gdn {
            &[cols / 2, cols / 2, cols]
        } else if gqa_shape(cols, units) {
            &[cols, cols / 4, cols / 4]
        } else if compact_shape(cols, units / 2) {
            &[units / 2, units / 2]
        } else {
            &[units]
        };
        let mut parts = bands
            .iter()
            .map(|&band| DeviceParam::new(ctx.clone(), &crate::Matrix::new(band, cols), false))
            .collect::<Result<Vec<_>, _>>()?;
        let w = buf(units * cols, 0)?;
        let dy = buf(r * units, 1)?;
        let x = buf(r * cols, 0)?;
        let mut dx = stream
            .alloc_zeros::<f32>(r * cols)
            .map_err(cuda_err("probe dx"))?;
        // Repeat with the known BF16 amax on both operands to validate
        // the cached-scale path independently of the standalone scans.
        let peak = |side| {
            stream
                .clone_htod(&[val(0, side).to_bits() >> 16])
                .map_err(cuda_err("probe peak"))
        };
        let (px, py) = (peak(0)?, peak(1)?);
        for repetition in 1..=2 {
            assert!(backward_pair(
                &ctx,
                &w.slice(..),
                &x.slice(..),
                &dy.slice(..),
                if repetition == 2 {
                    [Some(&px), Some(&py)]
                } else {
                    [None, None]
                },
                &mut dx,
                &mut parts.iter_mut().collect::<Vec<_>>(),
                r,
                if gdn && repetition == 2 { 1.0 } else { 0.0 }
            )?);
            let got = stream.clone_dtoh(&dx).map_err(cuda_err("fused dx"))?;
            for sample in 0..257usize {
                let i = sample * 541 % cols;
                let j = if sample == 256 {
                    r - 1
                } else {
                    sample * 827 % r
                };
                let expect = (0..units)
                    .map(|p| val(p * cols + i, 0) * val(j * units + p, 1))
                    .sum::<f32>();
                let copies = if gdn { repetition as f32 } else { 1. };
                assert!((got[j * cols + i] - expect * copies).abs() < 0.001);
            }
            for (index, part) in parts.iter_mut().enumerate() {
                let band = bands[index];
                let base = bands[..index].iter().sum::<usize>();
                let got = stream
                    .clone_dtoh(part.negated_grad_mut())
                    .map_err(cuda_err("fused dw"))?;
                for sample in 0..257usize {
                    let (i, j) = (sample * 541 % cols, sample * 827 % band);
                    let dot = (0..r)
                        .map(|p| val(p * cols + i, 0) * val(p * units + base + j, 1))
                        .sum::<f32>();
                    assert!(
                        (got[j * cols + i] + dot * repetition as f32).abs() < 0.001,
                        "fused FP8 weight gradient"
                    );
                }
            }
        }
        if units == cols && matches!(cols, 1536 | 2048 | 2560) {
            let mut narrow = stream
                .alloc_zeros::<half::bf16>(r * cols)
                .map_err(cuda_err("probe paired narrow dx"))?;
            assert!(backward_pair(
                &ctx,
                &w.slice(..),
                &x.slice(..),
                &dy.slice(..),
                [None, None],
                &mut narrow,
                &mut parts.iter_mut().collect::<Vec<_>>(),
                r,
                0.
            )?);
            let wide = stream.clone_dtoh(&dx).map_err(cuda_err("paired dx"))?;
            let got = stream
                .clone_dtoh(&narrow)
                .map_err(cuda_err("paired narrow dx"))?;
            for (a, b) in wide.into_iter().zip(got) {
                assert_eq!(half::bf16::from_f32(a), b);
            }
        }
        println!("FP8 fused backward {units} x {cols} rows={r} passed overwrite and accumulation");
    }
    finish();
    Ok(())
}
