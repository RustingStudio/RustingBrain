//! Per-update storage. The only owner holds the model mutably and exposes
//! fragment accumulation only. No entry lives through an optimizer update.
use super::*;
use crate::{
    Matrix, TokenBatch, TotalLoss, TransformerLm,
    gated_delta::GatedDeltaNet,
    gpu_gated_delta::DeviceGatedDelta,
    gpu_model::{Act, Gpu},
};
use std::{cell::RefCell, collections::HashMap};

#[derive(Clone)]
pub(super) struct Packed {
    pub(super) data: Arc<CudaSlice<u8>>,
    pub(super) scale: Arc<CudaSlice<f32>>,
}

#[derive(Default)]
struct Cache {
    // All keys point into the same, exclusively borrowed model. Keep the
    // immutable BF16 source alive as long as its device address is a key.
    gdn: HashMap<usize, Arc<DeviceGatedDelta>>,
    fusions: HashMap<usize, Arc<crate::gpu_model::FusionWeights>>,
    sources: HashMap<(usize, usize, bool), Arc<Act>>,
    layouts: HashMap<u64, [Option<Packed>; 2]>,
}

thread_local! {
    static ACTIVE:RefCell<Option<Cache>> = const { RefCell::new(None) };
}

/// Accumulate fragments of one Spark optimizer update. A new accumulator
/// starts empty. Reusing the packed weights costs additional device memory.
pub struct SparkFragments<'a> {
    model: &'a mut TransformerLm,
    cache: Option<Cache>,
}

impl<'a> SparkFragments<'a> {
    pub fn new(model: &'a mut TransformerLm, reuse: bool) -> Self {
        Self {
            model,
            cache: reuse.then(Cache::default),
        }
    }
    pub fn accumulate(
        &mut self,
        batch: &TokenBatch,
        memory: &Matrix,
        targets: usize,
        checkpoints: usize,
    ) -> Result<(TotalLoss, Matrix), NetworkError> {
        // Expose the cache only during this synchronous call into the graph.
        // Nothing from another model on this thread can see its contents.
        scoped(&mut self.cache, || {
            self.model.set_checkpoint(0..checkpoints);
            self.model.accumulate_spark_fragment(batch, memory, targets)
        })
    }
}

/// Reuse immutable SwiGLU packs across repeated passes of one forward.
/// An outer fragment accumulator already provides a longer-lived cache.
pub(crate) fn with_forward_packs<T>(
    enabled: bool,
    f: impl FnOnce() -> Result<T, NetworkError>,
) -> Result<T, NetworkError> {
    if !enabled || spark_fp8::mode().is_some() || ACTIVE.with(|cell| cell.borrow().is_some()) {
        return f();
    }
    scoped(&mut Some(Cache::default()), f)
}

fn scoped<T>(
    slot: &mut Option<Cache>,
    f: impl FnOnce() -> Result<T, NetworkError>,
) -> Result<T, NetworkError> {
    struct Guard<'a>(&'a mut Option<Cache>);
    impl Drop for Guard<'_> {
        fn drop(&mut self) {
            *self.0 = ACTIVE.with(|c| c.borrow_mut().take());
        }
    }
    let _scope = if slot.is_some() {
        ACTIVE.with(|c| {
            let mut active = c.borrow_mut();
            if active.is_some() {
                return Err(NetworkError::InvalidConfig("nested fragment cache".into()));
            }
            *active = slot.take();
            Ok(())
        })?;
        Some(Guard(slot))
    } else {
        None
    };
    f()
}

// Exercise the same device layout cache in verify_fp8 without requiring a
// full training model. The probe holds the allocation across both calls.
pub(super) fn probe(
    addr: u64,
    kind: usize,
    f: impl FnOnce() -> Result<(), NetworkError>,
) -> Result<(), NetworkError> {
    let mut cache = Cache::default();
    cache.layouts.insert(addr, [None, None]);
    let mut store = Some(cache);
    scoped(&mut store, f)?;
    assert!(store.unwrap().layouts[&addr][kind].is_some());
    assert!(ACTIVE.with(|c| c.borrow().is_none()));
    Ok(())
}

// GDN does not mutate layer weights during fragment accumulation. Share
// the assembled weights and optional BF16 projections in both directions.
pub(crate) fn gated_delta(
    gpu: &Gpu<'_>,
    layer: &GatedDeltaNet,
) -> Result<Arc<DeviceGatedDelta>, NetworkError> {
    ACTIVE.with(|cell| {
        let mut active = cell.borrow_mut();
        let Some(cache) = active.as_mut() else {
            return DeviceGatedDelta::from_params(gpu, layer).map(Arc::new);
        };
        let key = std::ptr::from_ref(layer) as usize;
        if let Some(weights) = cache.gdn.get(&key) {
            return Ok(weights.clone());
        }
        let mut packed = DeviceGatedDelta::from_params(gpu, layer)?;
        packed.pack_projections(gpu)?;
        if let Some(operands) = &packed.projected {
            for w in operands {
                let view = w.all();
                let (ptr, _guard) = view.device_ptr(&gpu.context.stream);
                cache.layouts.insert(ptr, [None, None]);
            }
        }
        let weights = Arc::new(packed);
        cache.gdn.insert(key, weights.clone());
        Ok(weights)
    })
}

// Only weights are immutable across fragments. Inputs, gates, row maps
// and their gradients must always belong to the current fragment.
pub(crate) fn fusion(
    layer: &crate::ngram_memory::MemoryFusion,
    make: impl FnOnce() -> Result<crate::gpu_model::FusionWeights, NetworkError>,
) -> Result<Arc<crate::gpu_model::FusionWeights>, NetworkError> {
    ACTIVE.with(|cell| {
        let mut active = cell.borrow_mut();
        let Some(cache) = active.as_mut() else {
            return make().map(Arc::new);
        };
        let key = std::ptr::from_ref(layer) as usize;
        if let Some(weights) = cache.fusions.get(&key) {
            return Ok(weights.clone());
        }
        let weights = Arc::new(make()?);
        cache.fusions.insert(key, weights.clone());
        Ok(weights)
    })
}

pub(crate) fn pack(
    ctx: &GpuContext,
    key: (usize, usize, bool),
    make: impl FnOnce() -> Result<Arc<Act>, NetworkError>,
) -> Result<Arc<Act>, NetworkError> {
    ACTIVE.with(|cell| {
        let mut cache = cell.borrow_mut();
        let Some(cache) = cache.as_mut() else {
            return make();
        };
        if let Some(src) = cache.sources.get(&key) {
            return Ok(src.clone());
        }
        let src = make()?;
        let ptr = {
            let view = src.all();
            let (ptr, _guard) = view.device_ptr(&ctx.stream);
            ptr
        };
        cache.layouts.insert(ptr, [None, None]);
        cache.sources.insert(key, src.clone());
        Ok(src)
    })
}

pub(super) fn find(addr: u64, kind: usize) -> Option<Packed> {
    ACTIVE.with(|c| {
        let cache = c.borrow();
        cache.as_ref()?.layouts.get(&addr)?[kind].clone()
    })
}

pub(super) fn save(
    addr: u64,
    kind: usize,
    stream: &Arc<CudaStream>,
    data: &CudaSlice<u8>,
    n: usize,
    scales: &CudaSlice<f32>,
) -> Result<(), NetworkError> {
    ACTIVE.with(|c| {
        let mut cache = c.borrow_mut();
        if let Some(layouts) = cache.as_mut().and_then(|c| c.layouts.get_mut(&addr)) {
            let _timer = fp8_profile::time(stream, "save_weight");
            let bytes = stream
                .clone_dtod(&data.slice(..n))
                .map_err(cuda_err("cache E4M3 weights"))?;
            let scale = stream
                .clone_dtod(&scales.slice(..1))
                .map_err(cuda_err("cache E4M3 scale"))?;
            layouts[kind] = Some(Packed {
                data: Arc::new(bytes),
                scale: Arc::new(scale),
            });
        }
        Ok(())
    })
}
