//! Optional single-update CUDA event traces of Spark training. Resolve events
//! after the step, never between the kernels being compared.
use super::{CudaStream, GemmConfig, cublasOperation_t::*};
use cudarc::driver::{CudaEvent, sys::CUevent_flags::CU_EVENT_DEFAULT};
use std::{cell::RefCell, collections::BTreeMap, sync::Arc};

type Sample = (&'static str, CudaEvent, CudaEvent);
type Tiles = BTreeMap<(&'static str, usize, usize, usize), usize>;
thread_local! {
    static STEP:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};
    static SAMPLES:RefCell<Option<Vec<Sample>>>=const{RefCell::new(None)};
    static TILES:RefCell<Tiles>=const{RefCell::new(BTreeMap::new())};
    static WORK:RefCell<BTreeMap<(&'static str,&'static str),Products>>=const{RefCell::new(BTreeMap::new())};
    static SECTION: std::cell::Cell<&'static str> = const { std::cell::Cell::new("other") };
}

/// Record the layouts actually submitted (including a repeated layer).
/// Keep specialized attention and recurrence tiles separate from GEMMs.
#[inline]
pub(crate) fn tiles(phase: &'static str, sequences: usize, width: usize, heads: usize, dim: usize) {
    if STEP.get() {
        TILES.with(|s| {
            *s.borrow_mut()
                .entry((phase, width, heads, dim))
                .or_default() += sequences
        });
    }
}

#[derive(Default)]
struct Products {
    calls: u64,
    flops: u128,
    bytes: u128,
}

impl Products {
    fn add(&mut self, shape: [usize; 3], batch: usize, input: usize, output: usize, add: bool) {
        let [m, n, k] = shape.map(|x| x as u128);
        self.calls += 1;
        self.flops += 2 * m * n * k * batch as u128;
        self.bytes += batch as u128
            * ((m + n) * k * input as u128 + m * n * output as u128 * (1 + u128::from(add)));
    }
}

/// Logical operand traffic (one read per input, one write per output,
/// plus the old output for beta != 0). Cache behavior, internal workspace
/// and elementwise kernels are outside this model.
#[inline]
pub(super) fn product(
    kind: &'static str,
    shape: [usize; 3],
    batch: usize,
    input: usize,
    output: usize,
    add: bool,
) {
    if STEP.get() {
        WORK.with(|w| {
            w.borrow_mut()
                .entry((SECTION.get(), kind))
                .or_default()
                .add(shape, batch, input, output, add)
        });
    }
}

#[test]
fn gemm_accounting_counts_batched_accumulation_and_padded_products() {
    let mut x = Products::default();
    x.add([3, 5, 7], 2, 2, 4, true);
    assert_eq!((x.calls, x.flops, x.bytes), (1, 420, 464));
    x.add([4, 8, 32], 1, 1, 2, false);
    assert_eq!((x.calls, x.flops, x.bytes), (2, 2468, 912));
}

/// Profile the one-based update selected by SPARK_FP8_PROFILE on this thread.
/// Use SPARK_STEP_PROFILE instead for inclusive model sections and GDN
/// subphases. That mode skips the fine-grained FP8 events.
/// Keep the returned guard alive until backward has completed.
#[must_use]
pub fn begin(step: usize) -> Option<Trace> {
    let selected = |key| {
        std::env::var(key)
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            == Some(step)
    };
    let whole = selected("SPARK_STEP_PROFILE");
    if !whole && !selected("SPARK_FP8_PROFILE") {
        return None;
    }
    STEP.set(whole);
    SAMPLES.with(|s| *s.borrow_mut() = Some(Vec::new()));
    Some(Trace(step, std::marker::PhantomData))
}

pub struct Trace(usize, std::marker::PhantomData<*const ()>);
impl Drop for Trace {
    fn drop(&mut self) {
        STEP.set(false);
        for ((phase, width, heads, dim), sequences) in
            TILES.with(|s| std::mem::take(&mut *s.borrow_mut()))
        {
            eprintln!(
                "tile_work step={} phase={phase} width={width} heads={heads} dim={dim} sequences={sequences}",
                self.0
            );
        }
        for ((section, kind), w) in WORK.with(|work| std::mem::take(&mut *work.borrow_mut())) {
            eprintln!(
                "gemm_work step={} type={kind} calls={} flops={} logical_bytes={} section={section}",
                self.0, w.calls, w.flops, w.bytes
            );
        }
        let Some(samples) = SAMPLES.with(|s| s.borrow_mut().take()) else {
            return;
        };
        let mut totals = BTreeMap::new();
        for (name, start, end) in samples {
            let Ok(ms) = start.elapsed_ms(&end) else {
                eprintln!("fp8_profile invalid CUDA timing");
                return;
            };
            let (n, sum) = totals.entry(name).or_insert((0usize, 0f64));
            *n += 1;
            *sum += f64::from(ms);
        }
        for (name, (n, sum)) in totals {
            eprintln!(
                "fp8_profile step={} phase={name} calls={n} ms={sum:.5}",
                self.0
            );
        }
    }
}

pub(crate) struct Timer<'a>(
    &'a Arc<CudaStream>,
    &'static str,
    Option<CudaEvent>,
    Option<&'static str>,
);
impl Drop for Timer<'_> {
    fn drop(&mut self) {
        if let Some(previous) = self.3 {
            SECTION.set(previous);
        }
        if let Ok(end) = self.0.record_event(Some(CU_EVENT_DEFAULT)) {
            SAMPLES.with(|s| {
                if let Some(samples) = s.borrow_mut().as_mut() {
                    samples.push((self.1, self.2.take().unwrap(), end));
                }
            });
        }
    }
}

pub(super) fn time<'a>(stream: &'a Arc<CudaStream>, name: &'static str) -> Option<Timer<'a>> {
    if STEP.get() {
        return None;
    }
    record(stream, name)
}

pub(crate) fn section<'a>(stream: &'a Arc<CudaStream>, name: &'static str) -> Option<Timer<'a>> {
    if !STEP.get() {
        return None;
    }
    record(stream, name)
}
fn record<'a>(stream: &'a Arc<CudaStream>, name: &'static str) -> Option<Timer<'a>> {
    if !SAMPLES.with(|s| s.borrow().is_some()) {
        return None;
    }
    Some(Timer(
        stream,
        name,
        Some(stream.record_event(Some(CU_EVENT_DEFAULT)).ok()?),
        // Attribute each GEMM once. Nested phase timers (e.g. projections)
        // keep the enclosing model section until its timer is dropped.
        match name {
            "ffn_fwd" | "ffn_bwd" => Some(SECTION.replace("ffn")),
            "gdn_fwd" | "gdn_bwd" => Some(SECTION.replace("gdn")),
            _ => None,
        },
    ))
}

// Same three operand layouts as the FP8 dispatcher. Do not charge
// attention or other narrow GEMMs to the FFN fallback.
pub(super) fn fallback<'a>(stream: &'a Arc<CudaStream>, c: &GemmConfig<f32>) -> Option<Timer<'a>> {
    if STEP.get() || !SAMPLES.with(|s| s.borrow().is_some()) {
        return None;
    }
    let (u, d, rows) = match (c.transa, c.transb) {
        (CUBLAS_OP_T, CUBLAS_OP_N) => (c.m, c.k, c.n),
        (CUBLAS_OP_N, CUBLAS_OP_N) => (c.k, c.m, c.n),
        (CUBLAS_OP_N, CUBLAS_OP_T) => (c.n, c.m, c.k),
        _ => return None,
    };
    if !matches!((u, d), (7936, 1280) | (1280, 3968)) {
        return None;
    }
    time(
        stream,
        if rows < super::spark_fp8::MIN_ROWS as i32 {
            "bf16_short"
        } else if rows % 32 != 0 {
            "bf16_irregular"
        } else {
            "bf16_aligned"
        },
    )
}
