use rusting_brain::{
    ExitedRows, GateForm, LoopConfig, MixerKind::*, MlaConfig, MorConfig, NgramMemoryConfig,
    TransformerConfig, gated_delta::GatedDeltaConfig,
};

pub const CORE_PARAMS: usize = 199_423_328;
pub const LOOKUP_VALUES: usize = 60_007_168;

/// The spark12 Cargo feature enables a direct mandatory first pass.
pub fn spark12() -> TransformerConfig {
    let mut c = TransformerConfig::default();
    let mut g = GatedDeltaConfig::default();
    g.n_heads = 8;
    g.key_dim = 64;
    g.value_dim = 128;
    g.gate_rank = 32;
    c.gated_delta = Some(g);
    c.d_model = 1024;
    c.d_ff = 2752;
    c.vocab_size = 16_384;
    c.tie_embeddings = true;
    c.n_layers = 16;
    c.mixers = vec![
        GatedDelta, Mla, GatedDelta, Mla, Attention, Mla, GatedDelta, Attention, GatedDelta,
        Attention, Mla, GatedDelta, Attention, Mla, GatedDelta, Mla,
    ];
    c.n_heads = 16;
    c.n_kv_heads = 4;
    c.head_dim = 64;
    c.attention_window = Some(2048);
    c.max_seq_len = 32_768;
    c.rope_base = 500_000.;
    c.mla = Some(MlaConfig::new(8, 64, 64, 128, 256));
    c.moe_layers = vec![];
    c.looping = Some(LoopConfig {
        start: 6,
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
        rows: 468_750,
        width: 16,
        pad_id: 16_379,
        seed: 0,
        fuse_before: vec![1, 6],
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
    assert_eq!(global, [1, 3, 5, 10, 13, 15]);
    assert_eq!(
        c.schedule(),
        [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
        ]
    );
    let spec = c.ngram_memory.unwrap();
    assert_eq!(spec.fuse_before, [1, 6]);
    let width = spec.width;
    let memory = rusting_brain::NgramMemory::new(spec, c.vocab_size).unwrap();
    assert_eq!(memory.total_rows() * width, LOOKUP_VALUES);
}
