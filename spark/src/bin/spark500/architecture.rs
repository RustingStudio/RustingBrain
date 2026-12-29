use rusting_brain::{
    ExitedRows, GateForm, LoopConfig, MixerKind::*, MlaConfig, MorConfig, MtpConfig,
    NgramMemoryConfig, TransformerConfig, gated_delta::GatedDeltaConfig,
};

pub const CORE_PARAMS: usize = 496_790_600;
pub const LOOKUP_VALUES: usize = 300_004_992;

pub const MTP_PARAMS: usize = 22_615_040;
pub const MTP_WEIGHT: f32 = 0.1;

/// Depth one predicts t+2, conditioned on the next token and the trunk.
/// The optional second depth shares the full head. A zero depth removes it.
pub fn spark500(depth: usize) -> TransformerConfig {
    let mut c = spark12();
    if depth > 0 {
        c.mtp = Some(MtpConfig::new(depth, Attention, MTP_WEIGHT));
    }
    c
}

#[test]
fn shared_prediction_head() {
    for depth in 0..=2 {
        let c = spark500(depth);
        c.validate().unwrap();
        let extra = if depth == 0 { 0 } else { MTP_PARAMS };
        assert_eq!(c.parameter_counts().total, CORE_PARAMS + extra);
        assert_eq!(c.mtp.as_ref().map(|h| h.depth).unwrap_or(0), depth);
        let mut trunk = c;
        trunk.mtp = None;
        assert_eq!(trunk, spark12());
    }
}

/// The spark12 Cargo feature enables a direct mandatory first pass.
pub fn spark12() -> TransformerConfig {
    let mut c = TransformerConfig::default();
    let mut g = GatedDeltaConfig::default();
    g.n_heads = 10;
    g.key_dim = 64;
    g.value_dim = 128;
    g.gate_rank = 32;
    c.gated_delta = Some(g);
    c.d_model = 1280;
    c.d_ff = 3968;
    c.vocab_size = 16_384;
    c.tie_embeddings = true;
    c.n_layers = 24;
    c.mixers = vec![
        GatedDelta, Attention, Mla, GatedDelta, Attention, GatedDelta, Mla, Attention, GatedDelta,
        Mla, GatedDelta, Attention, GatedDelta, Attention, Mla, GatedDelta, Attention, GatedDelta,
        Attention, Mla, GatedDelta, Attention, GatedDelta, Mla,
    ];
    c.n_heads = 20;
    c.n_kv_heads = 5;
    c.head_dim = 64;
    c.attention_window = Some(2048);
    c.max_seq_len = 65_536;
    c.rope_base = 500_000.;
    c.mla = Some(MlaConfig::new(10, 64, 64, 128, 320));
    c.moe_layers = vec![];
    c.looping = Some(LoopConfig {
        start: 10,
        len: 4,
        count: 2,
    });
    c.mor = Some(MorConfig {
        shares: vec![0.5],
        threshold_momentum: 0.99,
        aux_weight: 0.,
        alpha: 0.1,
        exited: ExitedRows::Visible,
        gate: GateForm::Plain,
    });
    c.ngram_memory = Some(NgramMemoryConfig {
        orders: vec![2, 3],
        heads: 4,
        rows: 2_343_750,
        width: 16,
        pad_id: 16_379,
        seed: 0,
        fuse_before: vec![2, 10],
    });
    c
}

#[test]
fn architecture_contract() {
    let c = spark12();
    c.validate().unwrap();
    let counts = c.parameter_counts();
    assert_eq!((counts.total, counts.active), (CORE_PARAMS, CORE_PARAMS));
    assert_eq!(c.attention_window, Some(2048));
    let global: Vec<_> = c
        .mixers
        .iter()
        .enumerate()
        .filter_map(|(i, m)| (*m == Mla).then_some(i))
        .collect();
    assert_eq!(global, [2, 6, 9, 14, 19, 23]);
    assert_eq!(
        c.schedule(),
        [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
            20, 21, 22, 23
        ]
    );
    let spec = c.ngram_memory.unwrap();
    assert_eq!(spec.fuse_before, [2, 10]);
    let width = spec.width;
    let memory = rusting_brain::NgramMemory::new(spec, c.vocab_size).unwrap();
    assert_eq!(memory.total_rows() * width, LOOKUP_VALUES);
}
