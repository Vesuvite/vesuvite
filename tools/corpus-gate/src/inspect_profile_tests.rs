use super::*;
use vesuvite_shader::v2::ir::{AccessRole, ImageShape, Width};
use vesuvite_shader::{AccessProvenance, AccessTexel, LoopCapGuard, ProvenanceArm};

fn inst(opcode: u16, operands: &[u32]) -> Vec<u32> {
    let mut out = vec![((operands.len() as u32 + 1) << 16) | u32::from(opcode)];
    out.extend(operands);
    out
}

fn synthetic_spirv_with_blocks_and_phis(phis: usize) -> Vec<u32> {
    let mut m = vec![0x0723_0203, 0x0001_0600, 0, 20 + phis as u32, 0];
    for words in [
        inst(17, &[1]),
        inst(19, &[2]),
        inst(21, &[3, 32, 0]),
        inst(33, &[4, 2]),
        inst(54, &[2, 1, 0, 4]),
        inst(op::LABEL, &[5]),
        inst(249, &[6]),
        inst(op::LABEL, &[6]),
    ] {
        m.extend(words);
    }
    for i in 0..phis {
        m.extend(inst(op::PHI, &[3, 10 + i as u32, 3, 5]));
    }
    m.extend(inst(253, &[]));
    m.extend(inst(56, &[]));
    m
}

fn header_fixture() -> ShaderHeaderMeta {
    ShaderHeaderMeta {
        digest_hex: "0011223344556677".to_string(),
        title_hex: "8899aabbccddeeff".to_string(),
        host_width: 32,
        profile_label: "07".to_string(),
        float_contract_label: "exact",
        robust_ssbo_loads: false,
        host_isa_rdna2_aco: false,
    }
}

fn ev(phase: Phase, pass: &'static str, round: u16, changed: bool, bb: u32, ba: u32, vb: u32, va: u32, us: u64) -> PassEvent {
    PassEvent {
        phase,
        pass,
        round,
        changed,
        blocks_before: bb,
        blocks_after: ba,
        values_before: vb,
        values_after: va,
        elapsed_us: us,
    }
}

fn sample_access(offset: u32, kind: DescKind, role: AccessRole, bounds_verified: bool, non_uniform: bool) -> AccessProvenance {
    AccessProvenance {
        offset,
        kind,
        role,
        arms: vec![ProvenanceArm::Root { slot: 0 }],
        bounds_verified,
        non_uniform,
        storage: false,
        texel: Some(AccessTexel::Float),
        depth: false,
        title_limit: None,
    }
}

#[test]
fn spirv_stats_counts_words_ops_phis_and_blocks() {
    let words = synthetic_spirv_with_blocks_and_phis(3);
    let stats = SpirvStats::of(&words).expect("valid synthetic spirv");
    assert_eq!(stats.words, words.len());
    assert_eq!(stats.ops, 13);
    assert_eq!(stats.phis, 3);
    assert_eq!(stats.blocks, 2);
    assert!(SpirvStats::of(&[1, 2, 3]).is_err());
}

#[test]
fn provenance_summary_tracks_kind_breakdown_access_sets_and_loop_caps() {
    let img = DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: true, msaa: false });
    let vp_a = VerifiedProvenance {
        compiler_verified: true,
        accesses: Some(vec![
            sample_access(0x10, DescKind::Buffer, AccessRole::Read, true, false),
            sample_access(0x20, img, AccessRole::Sample, true, true),
        ]),
        loop_caps: vec![LoopCap { offset: 0x40, limit: 1024 }],
        loop_cap_guards: Some(vec![LoopCapGuard { offset: 0x40, limit: 1024, has_report: false }]),
        has_loop_back_edges: true,
        has_loop_report: false,
    };
    let vp_reordered = VerifiedProvenance {
        accesses: Some(vec![
            sample_access(0x20, img, AccessRole::Sample, true, true),
            sample_access(0x10, DescKind::Buffer, AccessRole::Read, true, false),
        ]),
        ..vp_a.clone()
    };
    let sum_a = ProvenanceSummary::from_verified(&vp_a);
    let sum_b = ProvenanceSummary::from_verified(&vp_reordered);
    assert_eq!(sum_a.access_count, 2);
    assert_eq!(sum_a.accesses_by_kind.get("Buffer"), Some(&1));
    assert_eq!(sum_a.accesses_by_kind.get("Image"), Some(&1));
    assert_eq!(sum_a.bounds_verified_count, 2);
    assert_eq!(sum_a.non_uniform_count, 1);
    assert_eq!(sum_a.access_signatures, sum_b.access_signatures, "order-independent comparison");
    let line = sum_a.format_one_line();
    assert!(line.contains("verified=yes") && line.contains("Buffer=1, Image=1") && line.contains("loop_caps=1 [0x40(limit=1024)]"), "{line}");

    let missing = ProvenanceSummary::from_verified(&VerifiedProvenance::default());
    assert!(!missing.accesses_present);
    assert!(missing.format_one_line().contains("accesses=none"));
}

#[test]
fn pass_profile_aggregates_rounds_adds_phase_fallbacks_and_sorts_deterministically() {
    let phases = vec![
        ("decode", Duration::from_micros(200)),
        ("lift", Duration::from_micros(800)),
        ("opt", Duration::from_micros(2500)),
        ("bind", Duration::from_micros(500)),
        ("wave", Duration::from_micros(1500)),
        ("emit", Duration::from_micros(1000)),
    ];
    let events = vec![
        ev(Phase::Optimize, "opt::gvn", 0, true, 10, 9, 100, 80, 1200),
        ev(Phase::Optimize, "opt::gvn", 1, false, 9, 9, 80, 80, 300),
        ev(Phase::Optimize, "opt::dce", 0, true, 9, 8, 80, 70, 500),
        ev(Phase::Wave, "post::core_fold_gvn", 0, true, 8, 8, 70, 60, 1000),
    ];
    let rows = aggregate_pass_profile(&phases, &events);
    assert_eq!(rows.len(), 8);
    assert_eq!((rows[0].phase, rows[0].pass, rows[0].calls, rows[0].changed_calls, rows[0].elapsed_us), ("Optimize", "opt::gvn", 2, 1, 1500));
    assert_eq!((rows[0].blocks_delta, rows[0].values_delta), (Some(-1), Some(-20)));
    assert_eq!((rows[1].phase, rows[1].pass, rows[1].elapsed_us), ("Emit", "phase::emit", 1000));
    assert_eq!((rows[2].phase, rows[2].pass, rows[2].elapsed_us), ("Wave", "post::core_fold_gvn", 1000));
    assert_eq!((rows[3].phase, rows[3].pass, rows[3].elapsed_us), ("Lift", "phase::lift", 800));
    assert_eq!((rows[4].phase, rows[4].pass, rows[4].elapsed_us), ("Bind", "phase::bind", 500));
    assert_eq!((rows[5].phase, rows[5].pass, rows[5].elapsed_us), ("Optimize", "opt::dce", 500));
    assert_eq!((rows[6].phase, rows[6].pass, rows[6].elapsed_us), ("Wave", "wave::lower", 500));
    assert_eq!((rows[7].phase, rows[7].pass, rows[7].elapsed_us), ("Decode", "phase::decode", 200));
    assert!(!rows.iter().any(|r| r.pass == "phase::opt"), "opt pass events suppress phase::opt fallback");
    let pct_sum: f64 = rows.iter().map(|r| r.pct_of_total).sum();
    assert!((pct_sum - 100.0).abs() < 1e-6, "pct_sum={pct_sum}");
    assert!((rows[0].pct_of_total - 25.0).abs() < 1e-6);

    let fallback_rows = aggregate_pass_profile(&[("opt", Duration::from_micros(400)), ("emit", Duration::from_micros(600))], &[]);
    assert_eq!(fallback_rows.len(), 2);
    assert_eq!((fallback_rows[0].pass, fallback_rows[1].pass), ("phase::emit", "phase::opt"));
    assert!((fallback_rows[0].pct_of_total - 60.0).abs() < 1e-6);
}

#[test]
fn render_pass_profile_includes_header_table_and_final_summary() {
    let capture = ShaderRunCapture {
        disable_opt: false,
        stage: Some(HwStage::Cs),
        guest_wave64: Some(true),
        host_width: 32,
        workgroup_size: Some([64, 1, 1]),
        status: RunStatus::Ok,
        elapsed_ms: 6.25,
        wave_model: Some(WaveModel::IndependentHalves),
        phases: vec![
            ("decode", Duration::from_micros(200)),
            ("opt", Duration::from_micros(1000)),
            ("emit", Duration::from_micros(800)),
        ],
        pass_timings: vec![ev(Phase::Optimize, "opt::gvn", 0, true, 10, 8, 50, 40, 1000)],
        snapshots: vec![SnapshotSummary { at: Checkpoint::Wave, blocks: 8, values: 40, effects: 4 }],
        spirv_stats: Some(SpirvStats { words: 500, ops: 120, phis: 4, blocks: 8 }),
        provenance: Some(ProvenanceSummary::from_verified(&VerifiedProvenance {
            compiler_verified: true,
            accesses: Some(vec![sample_access(0x10, DescKind::Buffer, AccessRole::Read, true, false)]),
            loop_caps: vec![LoopCap { offset: 0x30, limit: 256 }],
            loop_cap_guards: None,
            has_loop_back_edges: true,
            has_loop_report: false,
        })),
    };
    let text = render_pass_profile(&header_fixture(), &capture);
    assert!(text.starts_with("== pass-profile ==\n"), "{text}");
    assert!(text.contains("digest=0011223344556677") && text.contains("stage=Cs guest=w64 host=w32") && text.contains("wg=64x1x1"), "{text}");
    assert!(text.contains("decode=0.200ms opt=1.000ms emit=0.800ms"), "{text}");
    assert!(text.contains("opt::gvn") && text.contains("50.0%") && text.contains("-2") && text.contains("-10"), "{text}");
    assert!(text.contains("outcome: OK") && text.contains("wave_model: IndependentHalves"), "{text}");
    assert!(text.contains("final_ir (Wave): blocks=8 values=40 effects=4"), "{text}");
    assert!(text.contains("spirv: words=500 ops=120 phis=4 blocks=8"), "{text}");
    assert!(text.contains("provenance: verified=yes accesses=1 (Buffer=1)") && text.contains("0x30(limit=256)"), "{text}");
}

#[test]
fn render_opt_diff_reports_deltas_route_diff_provenance_diff_and_pass_deltas() {
    let on_prov = ProvenanceSummary::from_verified(&VerifiedProvenance {
        compiler_verified: true,
        accesses: Some(vec![sample_access(0x10, DescKind::Buffer, AccessRole::Read, true, false)]),
        loop_caps: vec![],
        loop_cap_guards: Some(vec![]),
        has_loop_back_edges: false,
        has_loop_report: false,
    });
    let off_prov = ProvenanceSummary::from_verified(&VerifiedProvenance {
        compiler_verified: true,
        accesses: Some(vec![
            sample_access(0x10, DescKind::Buffer, AccessRole::Read, true, false),
            sample_access(0x24, DescKind::Sampler, AccessRole::Sample, true, false),
        ]),
        loop_caps: vec![LoopCap { offset: 0x50, limit: 1024 }],
        loop_cap_guards: Some(vec![]),
        has_loop_back_edges: true,
        has_loop_report: false,
    });
    let opt_on = ShaderRunCapture {
        disable_opt: false,
        stage: Some(HwStage::Ps),
        guest_wave64: Some(true),
        host_width: 32,
        workgroup_size: None,
        status: RunStatus::Ok,
        elapsed_ms: 4.5,
        wave_model: Some(WaveModel::IndependentHalves),
        phases: vec![],
        pass_timings: vec![
            ev(Phase::Optimize, "opt::gvn", 0, true, 12, 10, 100, 75, 1400),
            ev(Phase::Wave, "post::seal_mem_meta", 0, true, 10, 10, 75, 75, 200),
        ],
        snapshots: vec![],
        spirv_stats: Some(SpirvStats { words: 800, ops: 200, phis: 4, blocks: 10 }),
        provenance: Some(on_prov),
    };
    let opt_off = ShaderRunCapture {
        disable_opt: true,
        stage: Some(HwStage::Ps),
        guest_wave64: Some(true),
        host_width: 32,
        workgroup_size: None,
        status: RunStatus::Ok,
        elapsed_ms: 3.0,
        wave_model: Some(WaveModel::SplitExchange),
        phases: vec![],
        pass_timings: vec![ev(Phase::Wave, "post::seal_mem_meta", 0, true, 12, 12, 100, 100, 250)],
        snapshots: vec![],
        spirv_stats: Some(SpirvStats { words: 1000, ops: 250, phis: 8, blocks: 12 }),
        provenance: Some(off_prov),
    };
    let text = render_opt_diff(&OptDiffReport { header: header_fixture(), opt_on, opt_off });
    assert!(text.starts_with("== opt-diff ==\n"), "{text}");
    assert!(text.contains("elapsed: opt=ON 4.500ms | opt=OFF 3.000ms (delta=+1.500ms)"), "{text}");
    assert!(text.contains("wave_route: opt=ON IndependentHalves | opt=OFF SplitExchange [DIFFERS]"), "{text}");
    assert!(text.contains("status: [same]"), "{text}");
    assert!(text.contains("-200 (-20.0%)") && text.contains("-50 (-20.0%)") && text.contains("-4 (-50.0%)"), "{text}");
    assert!(text.contains("access_sets: DIFFERS (delta=-1, only_in_on=0, only_in_off=1)"), "{text}");
    assert!(text.contains("kind_deltas: Sampler=-1"), "{text}");
    assert!(text.contains("loop_caps: DIFFERS (delta=-1)"), "{text}");
    assert!(text.contains("runs=+1 changed=+1") && text.contains("opt::gvn"), "{text}");
}

#[test]
fn render_opt_diff_handles_one_side_refusal_cleanly() {
    let opt_on = ShaderRunCapture {
        disable_opt: false,
        stage: Some(HwStage::Cs),
        guest_wave64: Some(false),
        host_width: 32,
        workgroup_size: Some([32, 1, 1]),
        status: RunStatus::Ok,
        elapsed_ms: 2.0,
        wave_model: Some(WaveModel::Native(Width::W32)),
        phases: vec![],
        pass_timings: vec![ev(Phase::Optimize, "opt::fold", 0, true, 4, 2, 30, 12, 500)],
        snapshots: vec![],
        spirv_stats: Some(SpirvStats { words: 300, ops: 80, phis: 0, blocks: 2 }),
        provenance: Some(ProvenanceSummary::from_verified(&VerifiedProvenance::default())),
    };
    let opt_off = ShaderRunCapture {
        disable_opt: true,
        stage: Some(HwStage::Cs),
        guest_wave64: Some(false),
        host_width: 32,
        workgroup_size: Some([32, 1, 1]),
        status: RunStatus::Refused {
            phase: "Bind".to_string(),
            offset: Some(0x88),
            obligation: "unresolved descriptor".to_string(),
        },
        elapsed_ms: 1.0,
        wave_model: None,
        phases: vec![],
        pass_timings: vec![],
        snapshots: vec![],
        spirv_stats: None,
        provenance: None,
    };
    let text = render_opt_diff(&OptDiffReport { header: header_fixture(), opt_on, opt_off });
    assert!(text.contains("wave_route: opt=ON Native(W32) | opt=OFF none [DIFFERS]"), "{text}");
    assert!(text.contains("status: [DIFFERS]") && text.contains("REFUSED phase=Bind offset=0x88 obligation=\"unresolved descriptor\""), "{text}");
    assert!(text.contains("words             300        N/A                N/A"), "{text}");
    assert!(text.contains("opt=OFF: unavailable") && text.contains("access_sets: N/A") && text.contains("loop_caps: N/A"), "{text}");
}
