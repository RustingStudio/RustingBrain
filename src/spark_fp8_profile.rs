//! Optional single-update CUDA event traces of Spark training. Resolve events
//! after the step, never between the kernels being compared.
use super::{CudaStream, GemmConfig, cublasOperation_t::*};
use cudarc::driver::{CudaEvent, sys::CUevent_flags::CU_EVENT_DEFAULT};
use std::{cell::RefCell, collections::BTreeMap, sync::Arc};

type Sample = (&'static str, CudaEvent, CudaEvent);
thread_local! {
    static STEP:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};
    static SAMPLES:RefCell<Option<Vec<Sample>>>=const{RefCell::new(None)};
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

pub(crate) struct Timer<'a>(&'a Arc<CudaStream>, &'static str, Option<CudaEvent>);
impl Drop for Timer<'_> {
    fn drop(&mut self) {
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
