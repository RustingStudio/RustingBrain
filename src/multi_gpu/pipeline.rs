//! Two-rank CUDA exchange without peer access. Each side downloads its own
//! gradients once and uploads the peer's, in parallel, through portable pinned
//! pages. Both GPUs compute the same ordered FP32 sum. Only device tensors
//! travel here. Use GradientBuffer in host-only mode for the remaining slots.
use super::{Tensor, inventory};
use crate::{
    Matrix, NetworkError, Param, TokenBatch, TotalLoss, TransformerLm,
    cuda_training::{cfg, cuda_err},
};
use cudarc::driver::{
    CudaEvent, CudaFunction, CudaSlice, CudaStream, PinnedHostSlice, PushKernelArg,
};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, NetworkError>;
type Pages = PinnedHostSlice<u32>;
const DEPTH: usize = 8;

/// BF16 rounds *both* operands before weighting. FP32 is lossless.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Wire {
    F32,
    Bf16,
}

const KERNELS: &str = r#"
__device__ unsigned narrow(float x) {
    unsigned v=__float_as_uint(x);
    // Preserve nonfinites for the global pre-commit check, even a NaN
    // whose payload would otherwise disappear in truncation.
    if ((v&0x7fffffffu)>=0x7f800000u) return 0x7fc0u;
    return (v+0x7fffu+((v>>16)&1u))>>16;
}
extern "C" __global__ void send_grad(const float *g,unsigned *out,int n,int half_wire) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(!half_wire) { if(i<n)out[i]=__float_as_uint(g[i]);return; }
    if(i*2<n)out[i]=narrow(g[2*i]) | (2*i+1<n ? narrow(g[2*i+1])<<16 : 0u);
}
extern "C" __global__ void sum_grad(float *g,const unsigned *other,int n,int half_wire,
                                    int rank,float a,float b) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float x=g[i], y;
    if(half_wire){
        x=__uint_as_float(narrow(x)<<16);
        unsigned pair=other[i/2];
        y=__uint_as_float((i&1)?pair&0xffff0000u:pair<<16);
    }else y=__uint_as_float(other[i]);
    // No asymmetric FMA contraction across architectures.
    g[i]=__fadd_rn(__fmul_rn(rank?y:x,a),__fmul_rn(rank?x:y,b));
}
"#;

#[derive(Clone, Debug)]
struct Segment {
    index: usize,
    start: usize,
    count: usize,
    offset: usize,
}

struct Bucket {
    spans: Vec<Segment>,
    words: usize,
}

fn buckets(layout: &[Tensor], capacity: usize, wire: Wire) -> Vec<Bucket> {
    let width = if wire == Wire::Bf16 { 2 } else { 1 };
    let mut result = Vec::new();
    let mut bucket = Bucket {
        spans: Vec::new(),
        words: 0,
    };
    for t in layout.iter().filter(|t| t.device) {
        let mut start = 0;
        while start < t.rows * t.cols {
            let count = (t.rows * t.cols - start).min((capacity - bucket.words) * width);
            bucket.spans.push(Segment {
                index: t.index,
                start,
                count,
                offset: bucket.words,
            });
            bucket.words += count.div_ceil(width);
            start += count;
            if bucket.words == capacity {
                result.push(bucket);
                bucket = Bucket {
                    spans: Vec::new(),
                    words: 0,
                };
            }
        }
    }
    if bucket.words != 0 {
        result.push(bucket);
    }
    result
}

fn invalid(s: &str) -> NetworkError {
    NetworkError::InvalidConfig(s.into())
}

// An upload on the other context cannot record the page's original event.
// Return the allocation with the consumer's event instead of synchronizing
// its whole stream. Retain the page through DMA even on disconnect.
struct Upload {
    pin: Option<Pages>,
    done: CudaEvent,
}

impl Upload {
    fn reclaim(mut self) -> Result<Pages> {
        self.done
            .synchronize()
            .map_err(cuda_err("recycle gradient page"))?;
        Ok(self.pin.take().unwrap())
    }
}

impl Drop for Upload {
    fn drop(&mut self) {
        if self.pin.is_some() {
            let _ = self.done.synchronize();
        }
    }
}

struct Round {
    peer: Endpoint,
    factors: [f32; 2],
    received: usize,
}

impl Round {
    fn new(peer: Endpoint, factor: f32) -> Self {
        Self {
            peer,
            factors: [factor; 2],
            received: 0,
        }
    }
}

pub(crate) struct Window<'a> {
    pipe: &'a mut Pipeline,
    round: Round,
}

impl Window<'_> {
    pub(crate) fn prefetch(&mut self, model: &mut TransformerLm, ready: &[bool]) -> Result<()> {
        self.pipe.prefetch(model, ready, &mut self.round)
    }
}

struct Packet {
    index: usize,
    pages: Pages,
    // Attached to the first bucket only. A second job cannot consume a
    // packet from this call, since each update gets fresh endpoints.
    header: Option<(Arc<[Tensor]>, Wire, usize, f32)>,
}
/// Each endpoint belongs to one update. Dropping it wakes the other rank
/// on failure. The number of pages, not the number of tensors, bounds the queue.
pub struct Endpoint {
    rank: i32,
    tx: mpsc::Sender<Packet>,
    rx: mpsc::Receiver<Packet>,
    recycle: mpsc::Sender<Upload>,
    free: mpsc::Receiver<Upload>,
    timeout: Duration,
}

pub fn pair(timeout: Duration) -> [Endpoint; 2] {
    let (a, b) = mpsc::channel();
    let (c, d) = mpsc::channel();
    let (e, f) = mpsc::channel();
    let (g, h) = mpsc::channel();
    [
        Endpoint {
            rank: 0,
            tx: a,
            rx: d,
            recycle: e,
            free: h,
            timeout,
        },
        Endpoint {
            rank: 1,
            tx: c,
            rx: b,
            recycle: g,
            free: f,
            timeout,
        },
    ]
}

/// Per-worker reusable state. Recreate it when moving to a different CUDA context.
/// Exchange after the last local backward. On failure discard both replicas.
pub struct Pipeline {
    capacity: usize,
    layout: Arc<[Tensor]>,
    order: Arc<[Tensor]>,
    prefetched: usize,
    copying: Option<CudaEvent>,
    plan: Vec<Bucket>,
    pages: Vec<Pages>,
    stream: Arc<CudaStream>,
    send: CudaFunction,
    sum: CudaFunction,
    outgoing: CudaSlice<u32>,
    incoming: CudaSlice<u32>,
    wire: Wire,
}

impl Pipeline {
    /// Capacity is measured in bytes per pinned bucket, per rank.
    pub fn new(model: &mut TransformerLm, wire: Wire, bytes: usize) -> Result<Self> {
        if !(4..=256 << 20).contains(&bytes) || !bytes.is_multiple_of(4) {
            return Err(invalid("invalid gradient bucket capacity"));
        }
        let layout: Arc<[Tensor]> = inventory(model).into();
        // Keep checkpoint indices, but put the final transformer blocks
        // first on the wire. The embedding and prediction heads go last.
        let first = model.embedding.params_mut().len();
        let end = first
            + model
                .blocks
                .iter_mut()
                .map(|b| b.params_mut().len())
                .sum::<usize>();
        let mut order = layout.to_vec();
        order.sort_by_key(|t| {
            if (first..end).contains(&t.index) {
                end - t.index
            } else {
                usize::MAX
            }
        });
        let plan = buckets(&order, bytes / 4, wire);
        let capacity = plan
            .first()
            .ok_or_else(|| invalid("no CUDA gradients"))?
            .words;
        let stream = model
            .device
            .as_ref()
            .ok_or_else(|| invalid("missing CUDA device"))?
            .stream
            .clone();
        let ctx = stream.context();
        let module = ctx
            .load_module(
                crate::cuda_flash::compile_for(ctx, KERNELS)
                    .map_err(cuda_err("compile gradient exchange"))?,
            )
            .map_err(cuda_err("load gradient exchange"))?;
        let mut pages = Vec::new();
        for _ in 0..plan.len().min(DEPTH) {
            // SAFETY: initialize the allocation before passing it to a stream.
            // Portable pages allow DMA from the peer's CUDA context.
            let mut pin = unsafe {
                ctx.alloc_pinned_with_flags::<u32>(
                    capacity,
                    cudarc::driver::sys::CU_MEMHOSTALLOC_PORTABLE,
                )
            }
            .map_err(cuda_err("pin gradient pages"))?;
            pin.as_mut_slice()
                .map_err(cuda_err("initialize gradient pages"))?
                .fill(0);
            pages.push(pin);
        }
        Ok(Self {
            capacity: bytes,
            layout,
            order: order.into(),
            prefetched: 0,
            copying: None,
            plan,
            pages,
            wire,
            outgoing: stream
                .alloc_zeros(capacity)
                .map_err(cuda_err("gradient send buffer"))?,
            incoming: stream
                .alloc_zeros(capacity)
                .map_err(cuda_err("gradient receive buffer"))?,
            send: module
                .load_function("send_grad")
                .map_err(cuda_err("gradient pack"))?,
            sum: module
                .load_function("sum_grad")
                .map_err(cuda_err("gradient sum"))?,
            stream,
        })
    }

    /// A snapshot restored into a new model may have a new CUDA stream.
    pub fn rebind(&mut self, model: &mut TransformerLm) -> Result<()> {
        *self = Self::new(model, self.wire, self.capacity)?;
        Ok(())
    }

    pub fn wire_bytes(&self) -> usize {
        self.plan.iter().map(|b| b.words * 4).sum()
    }

    fn check(&self, model: &mut TransformerLm) -> Result<()> {
        if inventory(model) != self.layout.as_ref()
            || model
                .device
                .as_ref()
                .is_none_or(|d| !Arc::ptr_eq(&d.stream, &self.stream))
            || self.pages.len() != self.plan.len().min(DEPTH)
            || self.prefetched != 0
            || self.copying.is_some()
        {
            return Err(invalid("invalid gradient pipeline state"));
        }
        Ok(())
    }

    /// Final microbatch of a globally normalized update. The caller must
    /// already have rescaled earlier local microbatches to this batch's units.
    /// No optimizer step is taken. Exchange host-only gradients separately.
    pub fn finish_window(
        &mut self,
        model: &mut TransformerLm,
        peer: Endpoint,
        batch: &TokenBatch,
        memory: &Matrix,
        counts: &[usize],
    ) -> Result<(TotalLoss, Matrix, Vec<f32>, Instant)> {
        self.check(model)?;
        let total = counts
            .first()
            .copied()
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("missing global target count"))?;
        let factor = batch.predicted() as f32 / total as f32;
        let mut window = Window {
            pipe: self,
            round: Round::new(peer, factor),
        };
        let result = model.global_window_with(batch, memory, counts, Some(&mut window));
        let round = window.round;
        let synced = super::synchronize(model);
        let ready = Instant::now();
        // Drain outstanding reads even on a failed backward. The model
        // belongs to the caller again as soon as finish_window returns.
        if let Some(done) = self.copying.take() {
            done.synchronize()
                .map_err(cuda_err("finish gradient prefetch"))?;
        }
        let (loss, grad, stats) = result?;
        synced?;
        self.complete(model, round)?;
        Ok((loss, grad, stats, ready))
    }

    /// Use when the caller already finished its own backward pass.
    pub fn exchange(
        &mut self,
        model: &mut TransformerLm,
        peer: Endpoint,
        factor: f32,
    ) -> Result<()> {
        self.check(model)?;
        super::synchronize(model)?;
        self.complete(model, Round::new(peer, factor))
    }

    fn prefetch(
        &mut self,
        model: &mut TransformerLm,
        ready: &[bool],
        round: &mut Round,
    ) -> Result<()> {
        // Match TransformerLm::params_mut without assuming a fixed number
        // of tensors per block. Never enqueue a partially ready bucket.
        let mut eligible = vec![false; model.embedding.params_mut().len()];
        for (block, &done) in model.blocks.iter_mut().zip(ready) {
            eligible.resize(eligible.len() + block.params_mut().len(), done);
        }
        let count = self
            .plan
            .iter()
            .take(self.pages.len())
            .take_while(|b| b.spans.iter().all(|p| eligible.get(p.index) == Some(&true)))
            .count();
        if count == 0 || count == round.received {
            return Ok(());
        }
        // Fork after each stack so all producers precede the reads. Keep
        // only a completion event while the remaining blocks run. Holding
        // an extra stream open would turn on event waits for every kernel
        // argument throughout the rest of backward.
        let stream = self
            .stream
            .fork()
            .map_err(cuda_err("fork gradient prefetch"))?;
        // Both stages reuse the same device buffers. The second fork
        // must also wait for the first fork's last transfer.
        if let Some(previous) = &self.copying {
            stream
                .wait(previous)
                .map_err(cuda_err("order gradient prefetch"))?;
        }
        let mut enqueue = || -> Result<CudaEvent> {
            let mut params = model.params_mut();
            for (bucket, pin) in self
                .plan
                .iter()
                .zip(self.pages.iter_mut().rev())
                .take(count)
                .skip(self.prefetched)
            {
                Self::download(
                    &stream,
                    &self.send,
                    &mut self.outgoing,
                    self.wire,
                    bucket,
                    &mut params,
                    pin,
                )?;
            }
            // Only a peer that has finished backward can have published
            // packets. Never wait here for that point. On this stream the
            // original gradients have already been packed before any sum.
            while round.received < count {
                let Ok(packet) = round.peer.rx.try_recv() else {
                    break;
                };
                self.accept(round, packet, &mut params, &stream)?;
            }
            stream
                .record_event(None)
                .map_err(cuda_err("record gradient prefetch"))
        };
        match enqueue() {
            Ok(event) => self.copying = Some(event),
            Err(error) => {
                let _ = stream.synchronize();
                return Err(error);
            }
        }
        self.prefetched = count;
        Ok(())
    }

    fn download(
        stream: &Arc<CudaStream>,
        send: &CudaFunction,
        outgoing: &mut CudaSlice<u32>,
        wire: Wire,
        b: &Bucket,
        params: &mut [&mut Param],
        pin: &mut Pages,
    ) -> Result<()> {
        let half = i32::from(wire == Wire::Bf16);
        for part in &b.spans {
            let p = params[part.index].device.as_mut().unwrap();
            p.clear_grad()?;
            let g = p
                .negated_grad_mut()
                .slice(part.start..part.start + part.count);
            let mut dst = outgoing.slice_mut(part.offset..);
            let words = part.count.div_ceil(1 + half as usize);
            // SAFETY: the plan bounds both views and pads an odd BF16 tail.
            unsafe {
                stream
                    .launch_builder(send)
                    .arg(&g)
                    .arg(&mut dst)
                    .arg(&(part.count as i32))
                    .arg(&half)
                    .launch(cfg(words))
            }
            .map_err(cuda_err("pack gradient"))?;
        }
        // The pinned allocation records this transfer's completion event.
        stream
            .memcpy_dtoh(&outgoing.slice(..b.words), pin)
            .map_err(cuda_err("download gradient bucket"))
    }

    fn complete(&mut self, model: &mut TransformerLm, round: Round) -> Result<()> {
        let factor = round.factors[round.peer.rank as usize];
        if !factor.is_finite() || factor <= 0. {
            return Err(invalid("invalid gradient scale"));
        }
        // One nonblocking upload stream per update. Release it before
        // the next forward to avoid per-argument event waits in cudarc.
        let upload = self
            .stream
            .fork()
            .map_err(cuda_err("gradient upload stream"))?;
        let result = self.run(model, round, &upload);
        self.prefetched = 0;
        result
            .and(
                self.stream
                    .synchronize()
                    .map_err(cuda_err("finish gradient downloads")),
            )
            .and(
                upload
                    .synchronize()
                    .map_err(cuda_err("finish gradient sums")),
            )
    }

    fn run(
        &mut self,
        model: &mut TransformerLm,
        mut round: Round,
        upload: &Arc<CudaStream>,
    ) -> Result<()> {
        let mut params = model.params_mut();
        let depth = self.pages.len();
        let factor = round.factors[round.peer.rank as usize];
        let disconnected = || invalid("gradient peer failed or timed out");
        let mut sent = 0;
        for i in 0..self.plan.len() {
            let peer = &round.peer;
            // Queue multiple downloads before waiting for a peer. If the
            // other rank is still computing, the first flights overlap it.
            while sent < self.plan.len() && sent < i + depth {
                let mut pin = if let Some(pin) = self.pages.pop() {
                    pin
                } else {
                    peer.free
                        .recv_timeout(peer.timeout)
                        .map_err(|_| disconnected())?
                        .reclaim()?
                };
                if sent >= self.prefetched {
                    Self::download(
                        &self.stream,
                        &self.send,
                        &mut self.outgoing,
                        self.wire,
                        &self.plan[sent],
                        &mut params,
                        &mut pin,
                    )?;
                }
                let header =
                    (sent == 0).then(|| (self.order.clone(), self.wire, self.capacity, factor));
                peer.tx
                    .send(Packet {
                        index: sent,
                        pages: pin,
                        header,
                    })
                    .map_err(|_| disconnected())?;
                sent += 1;
            }
            if i >= round.received {
                let packet = peer
                    .rx
                    .recv_timeout(peer.timeout)
                    .map_err(|_| disconnected())?;
                self.accept(&mut round, packet, &mut params, upload)?;
            }
        }
        let peer = &round.peer;
        for _ in 0..depth {
            self.pages.push(
                peer.free
                    .recv_timeout(peer.timeout)
                    .map_err(|_| disconnected())?
                    .reclaim()?,
            );
        }
        Ok(())
    }

    fn accept(
        &mut self,
        round: &mut Round,
        packet: Packet,
        params: &mut [&mut Param],
        upload: &Arc<CudaStream>,
    ) -> Result<()> {
        let peer = &round.peer;
        let i = round.received;
        let bucket = &self.plan[i];
        let half = i32::from(self.wire == Wire::Bf16);
        let Packet {
            index,
            pages: pin,
            header,
        } = packet;
        if i == 0 {
            let (order, wire, capacity, other) =
                header.ok_or_else(|| invalid("missing gradient header"))?;
            if order != self.order
                || wire != self.wire
                || capacity != self.capacity
                || !other.is_finite()
                || other <= 0.
            {
                return Err(invalid("gradient plans do not match"));
            }
            round.factors[1 - peer.rank as usize] = other;
        }
        if index != i || pin.len() < bucket.words {
            return Err(invalid("gradient bucket mismatch"));
        }
        // Wait for this page only. The other downloads stay in flight.
        let src = &pin
            .as_slice()
            .map_err(cuda_err("receive gradient bucket"))?[..bucket.words];
        let queued = upload
            .memcpy_htod(src, &mut self.incoming)
            .and_then(|_| upload.record_event(None));
        let done = match queued {
            Ok(done) => done,
            Err(err) => {
                let _ = upload.synchronize();
                return Err(cuda_err("upload gradient bucket")(err));
            }
        };
        peer.recycle
            .send(Upload {
                pin: Some(pin),
                done,
            })
            .map_err(|_| invalid("gradient peer disconnected"))?;
        for part in &bucket.spans {
            let p = params[part.index].device.as_mut().unwrap();
            let mut g = p
                .negated_grad_mut()
                .slice_mut(part.start..part.start + part.count);
            let src = self.incoming.slice(part.offset..);
            // SAFETY: each segment has a matching packed span. cudarc
            // orders the earlier pack read before this in-place write.
            unsafe {
                upload
                    .launch_builder(&self.sum)
                    .arg(&mut g)
                    .arg(&src)
                    .arg(&(part.count as i32))
                    .arg(&half)
                    .arg(&peer.rank)
                    .arg(&round.factors[0])
                    .arg(&round.factors[1])
                    .launch(cfg(part.count))
            }
            .map_err(cuda_err("sum gradient"))?;
        }
        round.received += 1;
        Ok(())
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        // A failed backward may not have reached complete().
        if let Some(done) = &self.copying {
            let _ = done.synchronize();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independent of the training graph. A non-power-of-two bucket size
    // forces segmentation and recycling even for this tiny model.
    #[test]
    #[ignore = "requires two CUDA devices"]
    fn both_ranks_receive_the_ordered_weighted_sum() -> Result<()> {
        let value = |rank: usize, tensor: usize, index: usize| {
            ((index * 7 + tensor * 13 + rank * 19) % 103) as f32 * 0.0031 - 0.12
        };
        let worker = |rank: usize, peer: Endpoint, wire: Wire| -> Result<()> {
            let mut model = TransformerLm::builder()
                .vocab_size(32)
                .d_model(16)
                .n_layers(2)
                .heads(4, 2, 4)
                .d_ff(32)
                .moe_layers([])
                .max_seq_len(32)
                .seed(1)
                .build()?;
            model.to_cuda(rank, 256)?;
            let mut pipe = Pipeline::new(&mut model, wire, 4 * 257)?;
            for (i, p) in model.params_mut().into_iter().enumerate() {
                if let Some(d) = &mut p.device {
                    if d.is_frozen() {
                        continue;
                    }
                    d.grad_beta();
                    let g = d.negated_grad_mut();
                    let values: Vec<_> = (0..g.len()).map(|j| value(rank, i, j)).collect();
                    // This ordinary host vector must outlive the async copy.
                    pipe.stream
                        .memcpy_htod(&values, g)
                        .map_err(cuda_err("test upload"))?;
                    pipe.stream
                        .synchronize()
                        .map_err(cuda_err("test upload sync"))?;
                }
            }
            let factors = [0.35f32, 0.2];
            if rank == 0 {
                pipe.exchange(&mut model, peer, factors[rank])?;
            } else {
                // Simulate a slower worker. Require it to consume at least
                // one bucket before finishing the rest of backward. This
                // catches repacking an already reduced gradient, even if a
                // compact training fixture normally finishes in lockstep.
                let mut round = Round::new(peer, factors[rank]);
                let start = Instant::now();
                while round.received == 0 {
                    pipe.prefetch(&mut model, &[false, true], &mut round)?;
                    assert!(pipe.prefetched > 0);
                    if round.received == 0 {
                        assert!(start.elapsed() < Duration::from_secs(30));
                        std::thread::sleep(Duration::from_millis(1));
                    }
                }
                pipe.prefetch(&mut model, &[true, true], &mut round)?;
                pipe.copying
                    .take()
                    .unwrap()
                    .synchronize()
                    .map_err(cuda_err("test prefetch"))?;
                pipe.complete(&mut model, round)?;
            }
            for (i, p) in model.params_mut().into_iter().enumerate() {
                if let Some(d) = &mut p.device {
                    if d.is_frozen() {
                        continue;
                    }
                    let got = pipe
                        .stream
                        .clone_dtoh(d.negated_grad_mut())
                        .map_err(cuda_err("test result"))?;
                    pipe.stream
                        .synchronize()
                        .map_err(cuda_err("test result sync"))?;
                    for (j, &x) in got.iter().enumerate() {
                        let term = |r: usize| {
                            let v = value(r, i, j);
                            let operand = match wire {
                                Wire::F32 => v,
                                Wire::Bf16 => half::bf16::from_f32(v).to_f32(),
                            };
                            operand * factors[r]
                        };
                        assert_eq!(
                            x.to_bits(),
                            (term(0) + term(1)).to_bits(),
                            "rank={rank} tensor={i} index={j}"
                        );
                    }
                }
            }
            Ok(())
        };
        for wire in [Wire::F32, Wire::Bf16] {
            let [a, b] = pair(Duration::from_secs(30));
            std::thread::scope(|s| -> Result<()> {
                let first = s.spawn(|| worker(0, a, wire));
                let second = s.spawn(|| worker(1, b, wire));
                first.join().unwrap()?;
                second.join().unwrap()
            })?;
        }
        Ok(())
    }

    #[test]
    fn bucket_plan_pads_odd_bf16_tensors_and_preserves_indices() {
        let tensors = [(5, 5, true), (4, 1024, false), (2, 1, true), (0, 15, true)].map(
            |(index, cols, device)| Tensor {
                index,
                rows: 1,
                cols,
                device,
            },
        );
        for wire in [Wire::F32, Wire::Bf16] {
            let plan = buckets(&tensors, 5, wire);
            let mut visits = Vec::new();
            for bucket in &plan {
                let mut words = 0;
                for span in &bucket.spans {
                    assert_eq!(span.offset, words);
                    words += span.count.div_ceil(if wire == Wire::Bf16 { 2 } else { 1 });
                    visits.extend((span.start..span.start + span.count).map(|p| (span.index, p)));
                }
                assert_eq!(words, bucket.words);
                assert!(words > 0 && words <= 5);
            }
            let expected: Vec<_> = tensors
                .iter()
                .filter(|t| t.device)
                .flat_map(|t| (0..t.cols).map(move |p| (t.index, p)))
                .collect();
            assert_eq!(visits, expected);
            assert_eq!(
                plan.iter().map(|b| b.words).sum::<usize>(),
                if wire == Wire::Bf16 { 12 } else { 21 }
            );
        }
    }

    #[test]
    fn failed_peer_disconnects_data_and_recycling_queues() {
        let [a, b] = pair(Duration::from_secs(1));
        drop(a);
        assert!(matches!(
            b.rx.try_recv(),
            Err(mpsc::TryRecvError::Disconnected)
        ));
        assert!(matches!(
            b.free.try_recv(),
            Err(mpsc::TryRecvError::Disconnected)
        ));
    }
}
