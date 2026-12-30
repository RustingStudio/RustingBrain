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
    // Run the same fixtures, tolerances and recovery checks on either wire
    // format. Single-GPU and CPU references never enter a CUDA exchange.
    let transport = if devices.len() == 2 && devices[0].is_some() {
        std::env::var("RB_TEST_TRANSPORT").unwrap_or_else(|_| "host".into())
    } else {
        "host".into()
    };
    Team::with_transport(m, &placements, &transport, Duration::from_secs(60))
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

fn headed(mixed: bool, depth: usize) -> Result<(TransformerLm, NgramMemory)> {
    let mut c = tiny();
    if depth > 0 {
        c.mtp = Some(rusting_brain::MtpConfig::new(depth, Attention, 0.1));
    }
    let mem = NgramMemory::new(c.ngram_memory.clone().unwrap(), c.vocab_size)?;
    let mut m = TransformerLm::builder()
        .config(c)
        .optimizer(training::optimizer("adamw", 0.00015, 0.1, 0.95))
        .seed(2020)
        .z_loss(0.0001)
        .mixed_precision(mixed)
        .build()?;
    m.set_8bit_optimizer_state(true)?;
    Ok((m, mem))
}
fn digest(v: &[Vec<f32>; 3]) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    for x in v.iter().flatten() {
        h.update(x.to_le_bytes());
    }
    format!("{:x}", h.finalize())
}
fn rel(a: &[f32], b: &[f32]) -> f64 {
    let mut e = 0.;
    let mut s = 0.;
    for (&x, &y) in a.iter().zip(b) {
        e += f64::from(x - y).powi(2);
        s += f64::from(x).powi(2);
    }
    (e / s.max(1e-30)).sqrt()
}
#[test]
#[cfg(feature = "cuda")]
#[ignore = "two GPUs"]
fn spark500_parity() -> Result<()> {
    // Predeclared max absolute LM, MTP, relative gradient L2, weight,
    // sparse and replica error. Tiny 16K tied vocabulary, Adam8, both fusions.
    for (devices_a, devices_b, mixed, depth, n, limits) in [
        (
            vec![None],
            vec![Some(0)],
            false,
            1,
            1,
            [0.0001, 0.0001, 0.001, 1e-6, 1e-5],
        ),
        (
            vec![Some(0)],
            vec![Some(1)],
            false,
            2,
            1,
            [0.0001, 0.0001, 0.001, 1e-6, 1e-5],
        ),
        (
            vec![Some(0)],
            vec![Some(0), Some(1)],
            true,
            1,
            20,
            [0.02, 0.02, 0.10, 0.0001, 0.0001],
        ),
        (
            vec![Some(0)],
            vec![Some(1), Some(0)],
            true,
            2,
            3,
            [0.02, 0.02, 0.10, 0.0001, 0.0001],
        ),
        (
            vec![Some(0)],
            vec![Some(0), Some(1)],
            true,
            0,
            3,
            [0.02, 0.02, 0.10, 0.0001, 0.0001],
        ),
    ] {
        let (a, mut ma) = headed(mixed, depth)?;
        let (b, mut mb) = headed(mixed, depth)?;
        let mut single = team(a, &devices_a, 1)?;
        let mut compare = team(b, &devices_b, 1)?;
        for i in 0..n {
            let mut x = data(0);
            x[1] = x[0].clone();
            x[2].truncate(7);
            x[3].truncate(5);
            for w in &mut x {
                for id in w {
                    *id = (*id + i as u32) % 23;
                }
            }
            let masks: Vec<Vec<_>> = x
                .iter()
                .enumerate()
                .map(|(k, w)| {
                    (0..w.len())
                        .map(|j| j + 1 < w.len() && (j != 1 || k != 2))
                        .collect()
                })
                .collect();
            let first = if devices_b.len() == 1 {
                4
            } else {
                [2, 3, 1][i % 3]
            };
            let lr = 0.00015 * ((i + 1) as f32 / 1000.);
            let a = single.update_masked(&mut ma, &x, Some(&masks), 4, lr, 1.)?;
            let b = compare.update_masked(&mut mb, &x, Some(&masks), first, lr, 1.)?;
            assert_eq!(a.targets, vec![19, 16, 12][..=depth]);
            assert_eq!(a.targets, b.targets);
            assert_eq!(a.updates, b.updates);
            let va = state(&single, 0)?;
            let vb = state(&compare, 0)?;
            let errors = [
                (a.loss - b.loss).abs(),
                (a.mtp - b.mtp).abs(),
                rel(&single.gradients, &compare.gradients),
                max_diff(&va[0], &vb[0]) as f64,
                max_diff(&sparse(&ma), &sparse(&mb)) as f64,
            ];
            let checksum = digest(&vb);
            let mut other = String::new();
            if devices_b.len() == 2 {
                let v = state(&compare, 1)?;
                other = digest(&v);
                for k in 0..3 {
                    assert!(max_diff(&vb[k], &v[k]) <= 1e-7);
                }
            }
            println!(
                "A={devices_a:?} B={devices_b:?} depth={depth} mixed={mixed} update={} first={first} errors={errors:?} grad_max={} norm_err={} m1={} m2={} tau={} hash={checksum} other={other}",
                i + 1,
                max_diff(&single.gradients, &compare.gradients),
                (a.norm - b.norm).abs(),
                max_diff(&va[1], &vb[1]),
                max_diff(&va[2], &vb[2]),
                (a.threshold - b.threshold).abs()
            );
            for (e, l) in errors.into_iter().zip(limits) {
                assert!(e <= l, "{e} exceeds {l}");
            }
        }
    }
    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "two GPUs"]
fn spark500_resume() -> Result<()> {
    use rusting_brain::Precision;
    let temp = tempfile::tempdir()?;
    let path = temp.path();
    let ids = [Some(0), Some(1)];
    let (a, mut mem) = headed(true, 1)?;
    let mut origin = team(a, &ids, 1)?;
    origin.set_lookup_floor(0.000075);
    let mut rng = 2020u64;
    let next = |rng: &mut u64| -> Vec<Vec<u32>> {
        (0..8)
            .map(|_| {
                (0..16)
                    .map(|_| {
                        *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                        ((*rng >> 32) % 31) as u32
                    })
                    .collect()
            })
            .collect()
    };
    for k in 1..=3 {
        origin.update(
            &mut mem,
            &next(&mut rng),
            5,
            0.00015 * (k as f32 / 1000.),
            1.,
        )?;
    }
    let dir = path.to_owned();
    origin.primary(move |m| {
        m.save_bin(dir.join("head.rbw"), Precision::F32)?;
        m.save_optimizer_state(dir.join("adam"))?;
        Ok(())
    })?;
    mem.save(&path.join("lookup"))?;
    std::fs::write(
        path.join("cursor"),
        serde_json::to_vec(&(origin.step(), rng, origin.step() * 128))?,
    )?;
    let mut restored = TransformerLm::load_bin(path.join("head.rbw"))?;
    restored.load_optimizer_state(path.join("adam"))?;
    restored.set_8bit_optimizer_state(true)?;
    restored.set_mixed_precision(true);
    restored.set_z_loss(0.0001);
    let (step, mut other, positions): (usize, u64, usize) =
        serde_json::from_slice(&std::fs::read(path.join("cursor"))?)?;
    assert_eq!(
        (
            step,
            positions,
            restored.optimizer_step(),
            restored.depth_updates()
        ),
        (3, 384, 3, 24)
    );
    assert_eq!(
        restored.depth_thresholds(),
        origin.primary(|m| Ok(m.depth_thresholds().to_vec()))?
    );
    assert_eq!(restored.config.mtp.as_ref().unwrap().depth, 1);
    let mut loaded = NgramMemory::load(&path.join("lookup"))?;
    loaded.save(&path.join("verify"))?;
    assert_eq!(
        std::fs::read(path.join("lookup"))?,
        std::fs::read(path.join("verify"))?
    );
    let mut resumed = team(restored, &ids, 1)?;
    resumed.set_lookup_floor(0.000075);
    let a = state(&origin, 0)?;
    let b = state(&resumed, 0)?;
    println!(
        "restored errors w={} m={} v={}",
        max_diff(&a[0], &b[0]),
        max_diff(&a[1], &b[1]),
        max_diff(&a[2], &b[2])
    );
    assert_eq!(a[0], b[0]);
    for k in 1..3 {
        assert!(rel(&a[k], &b[k]) < 0.01);
    }
    for k in 4..=6 {
        let x = next(&mut rng);
        let y = next(&mut other);
        assert_eq!(x, y);
        let lr = 0.00015 * (k as f32 / 1000.);
        let a = origin.update(&mut mem, &x, 5, lr, 1.)?;
        let b = resumed.update(&mut loaded, &y, 5, lr, 1.)?;
        let error = max_diff(&state(&origin, 0)?[0], &state(&resumed, 0)?[0]);
        println!(
            "step={k} rng={rng} lm_err={} mtp_err={} tau_err={} weight_err={error}",
            (a.loss - b.loss).abs(),
            (a.mtp - b.mtp).abs(),
            (a.threshold - b.threshold).abs()
        );
        assert_eq!(a.updates, b.updates);
        assert!((a.loss - b.loss).abs() < 0.001 && (a.mtp - b.mtp).abs() < 0.001 && error < 1e-5);
    }
    assert!(max_diff(&sparse(&mem), &sparse(&loaded)) < 0.0001);
    Ok(())
}
