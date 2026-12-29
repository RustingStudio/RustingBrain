use super::*;
use crate::{
    architecture::spark12,
    generation::{self, Run},
    plan::{self, Slice},
    run::{SEED, rate},
    training,
};
use rusting_brain::{LoopConfig, MixerKind::*, MlaConfig, TransformerConfig};

fn tiny() -> TransformerConfig {
    // Keep the 16K tied vocabulary to exercise spark12's direct mandatory pass.
    let mut c = spark12();
    c.d_model = 32;
    c.d_ff = 64;
    c.n_heads = 4;
    c.n_kv_heads = 2;
    c.head_dim = 8;
    c.n_layers = 4;
    c.mixers = vec![Attention, GatedDelta, Mla, Attention];
    c.max_seq_len = 64;
    c.attention_window = Some(8);
    c.looping = Some(LoopConfig {
        start: 1,
        len: 2,
        count: 2,
    });
    c.mla = Some(MlaConfig::new(2, 4, 4, 8, 8));
    let g = c.gated_delta.as_mut().unwrap();
    g.n_heads = 2;
    g.key_dim = 8;
    g.value_dim = 16;
    g.gate_rank = 8;
    g.chunk = 8;
    let n = c.ngram_memory.as_mut().unwrap();
    n.heads = 2;
    n.width = 4;
    n.rows = 17;
    n.fuse_before = vec![0, 1];
    c
}

fn fresh(mixed: bool) -> Result<(TransformerLm, NgramMemory)> {
    let c = tiny();
    let mem = NgramMemory::new(c.ngram_memory.clone().unwrap(), c.vocab_size)?;
    let model = TransformerLm::builder()
        .config(c)
        .optimizer(training::optimizer("adamw", 2e-4, 0.1, 0.95))
        .seed(SEED)
        .z_loss(1e-4)
        .mixed_precision(mixed)
        .build()?;
    Ok((model, mem))
}

fn team(m: TransformerLm, devices: &[Option<usize>], micro: usize) -> Result<Team> {
    let placements: Vec<_> = devices
        .iter()
        .map(|&device| Placement {
            device,
            micro,
            blocks: 2,
            budget: 2048,
        })
        .collect();
    Team::new(m, &placements, false, Duration::from_secs(60))
}

fn data(i: usize) -> Vec<Vec<u32>> {
    let n = [4, 2, 1, 4][i];
    (0..n)
        .map(|w| {
            (0..32 / n)
                .map(|j| ((j * 7 + w * 3 + i) % 19) as u32)
                .collect()
        })
        .collect()
}

fn sparse(mem: &NgramMemory) -> Vec<f32> {
    let tables = mem.config().tables();
    let mut rows: Vec<_> = (0..mem.total_rows() as u32).collect();
    rows.resize(rows.len().next_multiple_of(tables), 0);
    let mut m = Matrix::new(0, 0);
    mem.gather(&rows, &mut m);
    m.data
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            assert!(x.is_finite() && y.is_finite());
            (x - y).abs()
        })
        .fold(0., f32::max)
}

fn state(team: &Team, rank: usize) -> Result<[Vec<f32>; 3]> {
    team.workers[rank].call(|r| {
        #[cfg(feature = "cuda")]
        r.model.sync_from_device()?;
        let mut v: [Vec<f32>; 3] = Default::default();
        for p in r.model.params_mut() {
            v[0].extend_from_slice(&p.value.data);
            let (m1, m2) = p.moments()?;
            v[1].extend_from_slice(&m1.data);
            v[2].extend_from_slice(&m2.data);
        }
        Ok(v)
    })
}

fn compare(ids: [Option<usize>; 2], mixed: bool) -> Result<()> {
    // Absolute limits declared before executing the fixture. The same GPUs
    // must agree much more closely with each other after the shared update.
    // loss, norm, gradient, weight, m1, m2, lookup, tau.
    let limits = if mixed {
        [0.02, 0.4, 0.2, 5e-6, 0.001, 0.0001, 5e-5, 0.001]
    } else if ids[0].is_some() {
        [1e-4, 0.003, 0.001, 5e-6, 1e-5, 1e-6, 5e-6, 1e-5]
    } else {
        [2e-5, 2e-4, 1e-4, 2e-6, 1e-6, 1e-7, 1e-6, 1e-6]
    };
    let (a, mut ma) = fresh(mixed)?;
    let (b, mut mb) = fresh(mixed)?;
    let mut one = team(a, &ids[..1], 1)?;
    let mut two = team(b, &ids, 2)?;
    for (i, first) in [3, 1, 1, 2].into_iter().enumerate() {
        let x = data(i);
        let ra = one.update(&mut ma, &x, x.len(), rate(i), 0.1)?;
        let rb = two.update(&mut mb, &x, first, rate(i), 0.1)?;
        assert!(ra.norm > 0.1 && rb.norm > 0.1);
        assert_eq!(ra.updates, rb.updates);
        assert_eq!(rb.updates, [4, 6, 7, 11][i]);
        let a = state(&one, 0)?;
        let b = state(&two, 0)?;
        let errors = [
            (ra.loss - rb.loss).abs() as f32,
            (ra.norm - rb.norm).abs(),
            max_diff(&one.gradients, &two.gradients),
            max_diff(&a[0], &b[0]),
            max_diff(&a[1], &b[1]),
            max_diff(&a[2], &b[2]),
            max_diff(&sparse(&ma), &sparse(&mb)),
            (ra.threshold - rb.threshold).abs(),
        ];
        println!(
            "ids={ids:?} mixed={mixed} update={} errors={errors:?}",
            i + 1
        );
        for (error, limit) in errors.into_iter().zip(limits) {
            assert!(error <= limit, "{error} > {limit}");
        }
        if i != 2 {
            let other = state(&two, 1)?;
            for k in 0..3 {
                assert!(max_diff(&b[k], &other[k]) <= 1e-7);
            }
        }
    }
    Ok(())
}

#[test]
fn uneven_partial_microbatches_and_handoff() -> Result<()> {
    compare([None, None], false)
}

#[test]
fn reference_clipping_and_warmup() -> Result<()> {
    let (mut reference, mut mem) = fresh(false)?;
    let (mut m, mut actual) = fresh(false)?;
    for model in [&mut m, &mut reference] {
        model.commit_window_quantiles(&[0.05; 100])?;
    }
    let mut replicas = team(m, &[None, None], 1)?;
    let windows = data(0);
    let mut quantiles = vec![];
    for w in &windows {
        let batch = TokenBatch::new(&[w])?;
        let (rows, gathered) = gather_memory(&mem, &batch);
        let (_, grad, q) = reference.accumulate_window_gradients(&batch, &gathered)?;
        mem.accumulate(&rows, &grad)?;
        quantiles.extend(q);
    }
    let norm = training::step(&mut reference, rate(0), windows.len(), 1.)?;
    reference.commit_window_quantiles(&quantiles)?;
    mem.step(5. * rate(0))?;
    let report = replicas.update(&mut actual, &windows, 3, rate(0), 1.)?;
    assert!((report.norm - norm).abs() < 2e-5);
    assert_eq!(report.updates, 104);
    assert_eq!(report.threshold, reference.depth_thresholds()[0]);
    assert_eq!(sparse(&mem), sparse(&actual));
    let weights: Vec<_> = reference
        .params_mut()
        .into_iter()
        .flat_map(|p| p.value.data.clone())
        .collect();
    assert!(max_diff(&state(&replicas, 0)?[0], &weights) < 1e-6);
    Ok(())
}

#[test]
fn generation_roundtrip_and_corruption() -> Result<()> {
    roundtrip([None, None])
}

fn roundtrip(devices: [Option<usize>; 2]) -> Result<()> {
    let temp = tempfile::tempdir()?;
    let run = Run::new(
        tiny(),
        Default::default(),
        [2048, 4096, 8192, 2048]
            .into_iter()
            .enumerate()
            .map(|(i, length)| Slice {
                input: "fixture".into(),
                length,
                start_position: 0,
                end_exclusive: 8192,
                updates: 1,
                step_before: i,
                step_after: i + 1,
            })
            .collect(),
    );
    let cuda = devices[0].is_some();
    let (a, mut ma) = fresh(cuda)?;
    let (b, mut mb) = fresh(cuda)?;
    let mut continuous = team(a, &devices, 1)?;
    let mut resumed = team(b, if cuda { &devices[..] } else { &devices[..1] }, 1)?;
    for i in 0..4 {
        let windows = data(i);
        let first = (windows.len() / 2).max(1);
        continuous.update(&mut ma, &windows, first, rate(i), 1.)?;
        let split = if resumed.workers.len() == 1 {
            windows.len()
        } else {
            first
        };
        resumed.update(&mut mb, &windows, split, rate(i), 1.)?;
        generation::save(temp.path(), &resumed, &mb, &run)?;
        let (m, memory, next) = generation::load(temp.path(), &run)?;
        assert_eq!(next, plan::cursor(&run.slices, i + 1)?);
        assert_eq!(m.depth_updates(), [4, 6, 7, 11][i]);
        drop(resumed);
        resumed = team(
            m,
            if i == 2 && !cuda {
                &devices[..1]
            } else {
                &devices[..]
            },
            1,
        )?;
        mb = memory;
    }
    for (a, b) in state(&continuous, 0)?.iter().zip(state(&resumed, 0)?) {
        let e = max_diff(a, &b);
        println!("restart error={e}");
        assert!(e < if cuda { 1e-4 } else { 1e-6 });
    }
    assert!(max_diff(&sparse(&ma), &sparse(&mb)) < 1e-6);
    assert_eq!(std::fs::read_dir(temp.path())?.count(), 2);
    let mut mismatch = run.clone();
    mismatch.inputs.insert("input".into(), "mismatch".into());
    assert!(generation::load(temp.path(), &mismatch).is_err());
    std::fs::write(temp.path().join("step-00000004/adam.opt"), b"truncated")?;
    assert!(generation::load(temp.path(), &run).is_err());
    Ok(())
}

fn failures(ids: [Option<usize>; 2]) -> Result<()> {
    for overflow in [true, false] {
        let (model, mut memory) = fresh(false)?;
        let mut replicas = team(model, &ids, 1)?;
        let before = sparse(&memory);
        replicas.overflow = overflow;
        if !overflow {
            replicas.inject = Some(1);
        }
        let err = replicas
            .update(&mut memory, &data(0), 2, rate(0), 1.)
            .unwrap_err();
        println!("rejected {err}");
        assert_eq!(replicas.step(), 0);
        for worker in &replicas.workers {
            assert_eq!(
                worker.call(|r| Ok((r.model.optimizer_step(), r.model.depth_updates())))?,
                (0, 0)
            );
        }
        memory.step(1.)?;
        assert_eq!(sparse(&memory), before);
        assert!(replicas.primary(|_| Ok(())).is_err());
    }
    Ok(())
}

#[test]
fn overflow_worker_error_and_timeout() -> Result<()> {
    failures([None, None])?;
    let (model, _) = fresh(false)?;
    let mut w = Worker::new(
        model,
        Placement {
            device: None,
            micro: 1,
            blocks: 0,
            budget: 0,
        },
        Duration::from_secs(5),
    )?;
    w.timeout = Duration::from_millis(5);
    assert!(
        w.call(|_| {
            std::thread::sleep(Duration::from_millis(100));
            Ok(())
        })
        .is_err()
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA ordinals 0 and 1"]
fn two_cuda_devices() -> Result<()> {
    compare([Some(0), Some(1)], false)?;
    compare([Some(1), Some(0)], true)?;
    roundtrip([Some(0), Some(1)])?;
    failures([Some(0), Some(1)])
}
