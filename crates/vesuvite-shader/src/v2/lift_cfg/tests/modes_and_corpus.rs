use super::*;

#[test]
fn mode_setreg_constant_folds_into_sites() {
    let s = lift(&cs(
        false,
        &[sopk(0x15, 0, 0x801), 3, vop2(3, 0, V + 1, 2), END],
    ))
    .unwrap();
    assert_eq!(site_at(&s, 8).mode.round32, Rounding::Zero);
    assert_eq!(s.sites.len(), 1);
}

/// `s_cbranch_scc0` over `s_setreg_imm32_b32 hwreg, 3`, then `inst` at offset 16 under the joined MODE.
fn setreg_on_one_path(hwreg: u16, inst: u32) -> NativeProgram {
    cs(
        false,
        &[sopc(6, 0, 1), sopp(5, 2), sopk(0x15, 0, hwreg), 3, inst, END],
    )
}

fn alu(s: Skeleton) -> Result<Skeleton, V2Error> {
    super::super::super::lift_alu::lift_skeleton(s)
}

const ROUND32: u16 = 0x801;
/// The PS witness `s_setreg_imm32_b32 hwreg(HW_REG_MODE, 2, 2)`: FP16/64 rounding only.
const ROUND16: u16 = 0x881;
const V_ADD_F32: u32 = 3;
const V_CVT_PKRTZ_F16_F32: u32 = 0x2f;
const V_ADD_F16: u32 = 0x32;

#[test]
fn dynamic_mode_refuses_the_reader_of_the_unknown_field() {
    let s = lift(&setreg_on_one_path(ROUND32, vop2(V_ADD_F32, 0, V + 1, 2))).unwrap();
    assert_eq!(site_at(&s, 16).mode_unknown, 0x3);
    let r = refusal(alu(s));
    assert_eq!((r.offset, r.obligation), (Some(16), "dynamic MODE"));
}

#[test]
fn mode_join_keeps_fields_every_path_agrees_on() {
    let s = lift(&setreg_on_one_path(ROUND16, vop2(V_ADD_F32, 0, V + 1, 2))).unwrap();
    let site = site_at(&s, 16);
    assert_eq!(site.mode_unknown, 0xC);
    assert_eq!(site.mode.round32, Rounding::NearestEven);
    alu(s).unwrap();
    let pkrtz = lift(&setreg_on_one_path(ROUND16, vop2(V_CVT_PKRTZ_F16_F32, 0, V + 1, 2)));
    alu(pkrtz.unwrap()).expect("v_cvt_pkrtz ignores FP_ROUND");
    let f16 = lift(&setreg_on_one_path(ROUND16, vop2(V_ADD_F16, 0, V + 1, 2))).unwrap();
    let r = refusal(alu(f16));
    assert_eq!((r.offset, r.obligation), (Some(16), "dynamic MODE"));
}

#[test]
fn f32_interpolation_reads_only_fp32_mode() {
    // `v_interp_p1_f32 v1, v0, attr0.x`
    let p1 = 0xC800_0000 | 1 << 18;
    for (hwreg, ok) in [(ROUND16, true), (ROUND32, false)] {
        let code = [sopc(6, 0, 1), sopp(5, 2), sopk(0x15, 0, hwreg), 3, p1, END];
        let r = lift(&ps(Vec::new(), &code));
        match ok {
            true => assert_eq!(site_at(&r.unwrap(), 16).mode_unknown, 0xC),
            false => assert_eq!(refusal(r).obligation, "dynamic MODE"),
        }
    }
}

#[test]
fn setreg_of_a_register_makes_only_its_field_unknown() {
    for (inst, ok) in [(V_ADD_F32, true), (V_ADD_F16, false)] {
        let s = lift(&cs(false, &[sopk(0x13, 0, ROUND16), vop2(inst, 0, V + 1, 2), END]));
        let s = s.unwrap();
        assert_eq!(site_at(&s, 4).mode_unknown, 0xC);
        assert_eq!(alu(s).is_ok(), ok, "VOP2 op {inst:#x}");
    }
    let r = refusal(lift(&cs(false, &[sopk(0x13, 0, 31 << 11 | 23 << 6 | 1), END])));
    assert_eq!(r.obligation, "s_setreg sets a MODE bit that changes execution");
}

#[test]
fn mode_rejoins_once_both_paths_rewrite_the_field() {
    let s = lift(&cs(
        false,
        &[
            sopc(6, 0, 1),
            sopp(5, 2),
            sopk(0x15, 0, ROUND32),
            3,
            sopk(0x15, 0, ROUND32),
            0,
            vop2(V_ADD_F32, 0, V + 1, 2),
            END,
        ],
    ))
    .unwrap();
    assert_eq!(site_at(&s, 24).mode_unknown, 0);
    alu(s).unwrap();
}

#[test]
fn movrel_constant_m0_is_register() {
    let s = lift(&cs(
        false,
        &[
            sop1(3, 124, 130),
            vop1(1, 3, V + 9),
            vop1(0x43, 0, V + 1),
            END,
        ],
    ))
    .unwrap();
    let read = use_of(site_at(&s, 8), Operand::Src(0));
    assert_eq!(strip(&s, read), def_of(site_at(&s, 4), Operand::Dst(0)));
    sealed(s);
}

fn selects(s: &Skeleton, site: &Site) -> usize {
    site.prelude
        .iter()
        .filter(|&&v| matches!(op(s, v), Op::Select { .. }))
        .count()
}

#[test]
fn movrels_dynamic_m0_selects_among_the_program_vgprs() {
    let s = lift(&cs(
        false,
        &[sop1(3, 124, 4), vop1(0x43, 0, V + 1), END],
    ))
    .unwrap();
    let site = site_at(&s, 4);
    let read = use_of(site, Operand::Src(0));
    let Op::Select { condition, .. } = op(&s, read) else {
        panic!("{:?}", op(&s, read))
    };
    assert!(matches!(
        op(&s, *condition),
        Op::Int(IntOp::Cmp { op: CmpOp::Eq, .. }, _)
    ));
    assert_eq!(selects(&s, site), 15, "v1..v15 of 16 VGPRs");
    sealed(s);
}

#[test]
fn movreld_dynamic_m0_routes_the_write_to_every_candidate() {
    let s = lift(&cs(
        false,
        &[
            sop1(3, 124, 4),
            vop1(0x42, 2, V + 9),
            vop1(1, 0, V + 5),
            END,
        ],
    ))
    .unwrap();
    let movreld = site_at(&s, 4);
    assert_eq!(selects(&s, movreld), 14, "v2..v15 of 16 VGPRs");
    let read = strip(&s, use_of(site_at(&s, 8), Operand::Src(0)));
    let Op::Select { yes, .. } = op(&s, read) else {
        panic!("{:?}", op(&s, read))
    };
    assert_eq!(strip(&s, *yes), def_of(movreld, Operand::Dst(0)));
    sealed(s);
}

#[test]
fn movrelsd_2_splits_the_m0_index_fields() {
    let s = lift(&cs(
        false,
        &[
            vop1(1, 3, V + 9),
            sop1(3, 124, 255),
            0x0003_0001,
            vop1(0x48, 4, V + 2),
            vop1(1, 0, V + 7),
            END,
        ],
    ))
    .unwrap();
    let moved = site_at(&s, 12);
    assert_eq!(
        strip(&s, use_of(moved, Operand::Src(0))),
        def_of(site_at(&s, 0), Operand::Dst(0)),
        "source v2 + M0[9:0] = v3"
    );
    let read = strip(&s, use_of(site_at(&s, 16), Operand::Src(0)));
    assert_eq!(read, def_of(moved, Operand::Dst(0)), "destination v4 + M0[25:16] = v7");
    sealed(s);
}

#[test]
fn uninitialized_vgpr_reads_zero_not_undef() {
    let s = lift(&cs(false, &[vop1(1, 0, V + 7), END])).unwrap();
    let read = use_of(site_at(&s, 0), Operand::Src(0));
    assert_eq!(s.module.values[read.index()].ty, Ty::U32);
    assert!(matches!(op(&s, read), Op::Bits(0)));
}

#[test]
fn user_sgpr_inputs_filled_by_a() {
    let mut n = cs(false, &[vop1(1, 0, 1), END]);
    n.io = StageIo::Cs(ComputeIo {
        rsrc2: 2 << 1,
        threads: [64, 1, 1],
    });
    let code = gfx10::decode(&n.code).unwrap();
    let options = options();
    let raw = LiftInput {
        container: &[],
        native: &n,
        instructions: &code,
        options: &options,
    };
    let s = LiftCfg.lift(&raw, ()).unwrap();
    let read = strip(&s, use_of(site_at(&s, 0), Operand::Src(0)));
    assert!(matches!(op(&s, read), Op::Input(Input::UserSgpr(1))));
    let block0 = &s.module.blocks[0].instructions;
    assert!(block0.contains(&read));
}

#[test]
fn export_patch_srcs_resolve_window_entry_ssa() {
    let full = exp(0, false, 0xF, [4, 5, 6, 7]);
    let patch = ExportPatch {
        mrt: 0,
        offset: 1,
        code: vec![NOP, full[0], full[1]],
    };
    let compr = exp(0, true, 0xF, [4, 5, 0, 0]);
    let words = [
        vop1(1, 4, V + 8),
        vop2(0x2f, 4, V + 4, 5),
        compr[0],
        compr[1],
        END,
    ];
    let s = lift(&ps(vec![patch.clone()], &words)).unwrap();
    let before = site_at(&s, 0);
    assert!(lane_select(&s, before).is_none(), "the PS entry EXEC write covers helper lanes");
    let entry_v4 = def_of(before, Operand::Dst(0));
    let site = site_at(&s, 8);
    let p = site.patch.expect("patch site");
    assert_eq!(p.srcs, [Some(4), Some(5), Some(6), Some(7)]);
    assert_eq!(site.effects.len(), 2);
    assert_eq!(strip(&s, use_of(site, Operand::PatchSrc(0))), entry_v4);
    let window_def = def_of(site_at(&s, 4), Operand::Dst(0));
    assert_ne!(strip(&s, use_of(site, Operand::PatchSrc(0))), window_def);
    assert!(matches!(
        op(&s, use_of(site, Operand::PatchSrc(1))),
        Op::Bits(0)
    ));
    sealed(s);
    let mut escape = words.to_vec();
    escape.pop();
    escape.extend([vop1(1, 9, V + 4), END]);
    let r = refusal(lift(&ps(vec![patch], &escape)));
    assert_eq!(
        (r.offset, r.obligation),
        (Some(16), "export patch window definition escapes")
    );
}

#[test]
fn pixel_export_done_vm_reserves_export_and_kill_slots() {
    let e = exp(0, false, 1, [0, 0, 0, 0]);
    let s = lift(&ps(Vec::new(), &[e[0], e[1], END])).unwrap();
    let site = site_at(&s, 0);
    assert_eq!(site.effects.len(), 2);
    assert_eq!(
        site.uses.iter().map(|u| u.operand).collect::<Vec<_>>(),
        [Operand::Src(0)]
    );
}

#[test]
fn natural_loop_structures_with_header_phis() {
    let s = lift(&cs(
        false,
        &[
            sop1(3, 2, 128),
            sop2(2, 2, 2, 129),
            sopc(7, 2, 3),
            sopp(5, -3),
            END,
        ],
    ))
    .unwrap();
    let header = s
        .module
        .regions
        .iter()
        .find_map(|n| match n {
            StructuredNode::Loop { header, .. } => Some(*header),
            _ => None,
        })
        .expect("loop region");
    let add = site_at(&s, 4);
    let phi = use_of(add, Operand::Src(0));
    let Op::Phi(arms) = op(&s, phi) else {
        panic!("{:?}", op(&s, phi))
    };
    assert_eq!(arms.len(), 2);
    assert!(s.module.blocks[header.0].instructions.contains(&phi));
    let mut s = s;
    let init = def_of(site_at(&s, 0), Operand::Dst(0));
    let mut cx = s.cx(SiteId(0), Owner::B);
    let edges = cx.block_incoming_edges(header);
    assert_eq!(edges.len(), 2);
    let head = cx.push_at_head(
        header,
        Ty::U32,
        Op::Phi(edges.iter().map(|&e| (e, init)).collect()),
    );
    let m = sealed(s);
    let leading: Vec<_> = m.blocks[header.0]
        .instructions
        .iter()
        .take_while(|v| matches!(m.values[v.index()].op, Op::Phi(_)))
        .copied()
        .collect();
    assert!(
        leading.len() >= 2 && leading.iter().any(|v| m.values[v.index()].ty == Ty::U32),
        "{leading:?} {head:?}"
    );
}

#[test]
fn a_value_pushed_after_an_anchor_is_placed_right_after_it() {
    let mut s = lift(&cs(false, &[sop1(3, 2, 128), sop1(3, 3, 129), sop1(3, 4, 130), END])).unwrap();
    let anchor = def_of(site_at(&s, 0), Operand::Dst(0));
    let mut cx = s.cx(SiteId(2), Owner::B);
    cx.push_after(anchor, Ty::U32, Op::Int(IntOp::Mul, Args::new(&[anchor, anchor])));
    let m = sealed(s);
    let block = &m.blocks[m.entry.0].instructions;
    let at = block
        .iter()
        .position(|v| matches!(&m.values[v.index()].op, Op::Int(IntOp::Mul, _)))
        .expect("placed in the entry block");
    let Op::Int(_, args) = &m.values[block[at].index()].op else { unreachable!() };
    let anchored = args.as_slice()[0];
    assert_eq!(block[at - 1], anchored, "an anchored value sits right after its anchor, not at the pushing site");
    assert!(at + 1 < block.len(), "the later sites' values follow it");
}

#[test]
fn two_dword_reads_compose_and_extract_through_a_dword_vector() {
    let s = lift(&cs(
        false,
        &[
            sop1(3, 2, 129),
            sop1(3, 3, 130),
            sop1(4, 0, 2),
            vop1(1, 0, 1),
            END,
        ],
    ))
    .unwrap();
    let pair = use_of(site_at(&s, 8), Operand::Src(0));
    let Op::Bitcast(composed) = op(&s, pair) else {
        panic!("{:?}", op(&s, pair))
    };
    assert_eq!(s.module.values[composed.index()].ty, Ty::V(Scalar::U32, 2));
    let hi = use_of(site_at(&s, 12), Operand::Src(0));
    let Op::Extract { value, index: 1 } = op(&s, hi) else {
        panic!("{:?}", op(&s, hi))
    };
    assert_eq!(s.module.values[value.index()].ty, Ty::V(Scalar::U32, 2));
    sealed(s);
}

#[test]
fn returning_cmpswap_writes_only_its_result_dword() {
    let s = lift(&cs(
        false,
        &[
            vop1(1, 5, V + 9),
            0xE0C4_6000,
            0x8000_0406,
            vop1(1, 0, V + 5),
            END,
        ],
    ))
    .unwrap();
    let read = strip(&s, use_of(site_at(&s, 12), Operand::Src(0)));
    assert_eq!(read, def_of(site_at(&s, 0), Operand::Dst(0)));
    sealed(s);
}

#[test]
fn exitless_loops_lift_and_seal() {
    for words in [
        &[sopp(2, -1), END][..],
        &[sopc(6, 0, 1), sopp(4, 1), END, sopp(2, -4), END],
    ] {
        let s = lift(&cs(false, words)).unwrap_or_else(|e| panic!("{e:?}"));
        assert!(
            s.module
                .regions
                .iter()
                .any(|n| matches!(n, StructuredNode::Loop { .. }))
        );
        sealed(s);
    }
}

/// A dispatch merging two continuations: S0 reaches it from the arm that leaves for a target where S0 is dead.
#[test]
fn dispatch_phis_zero_registers_dead_at_the_routed_target() {
    let s = lift(&cs(
        false,
        &[
            sopc(6, 1, 2),
            sopp(5, 5),
            sop1(3, 0, 137),
            sopp(5, 5),
            sop1(3, 0, 139),
            sopp(2, 0),
            sopp(2, 1),
            sop1(3, 0, 135),
            vop1(1, 0, 0),
            vop1(1, 1, V + 2),
            END,
        ],
    ))
    .unwrap();
    let dead = def_of(site_at(&s, 8), Operand::Dst(0));
    let read = strip(&s, use_of(site_at(&s, 32), Operand::Src(0)));
    let mut leaves = Vec::new();
    let mut work = vec![read];
    let mut seen = FxSet::default();
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        match op(&s, v) {
            Op::Phi(arms) => work.extend(arms.iter().map(|&(_, a)| strip(&s, a))),
            _ => leaves.push(v),
        }
    }
    assert!(!leaves.contains(&dead), "{leaves:?}");
    assert!(leaves.iter().any(|&v| matches!(op(&s, v), Op::Bits(0))), "{leaves:?}");
    sealed(s);
}

#[test]
fn elided_effect_is_compacted_out_at_seal() {
    let mut s = lift(&cs(false, &[sopp(0x0a, 0), END])).unwrap();
    let before = s.module.values.len();
    let token = s.cx(SiteId(0), Owner::D).elide_effect().unwrap();
    assert!(matches!(op(&s, token.0), Op::EntryEffect));
    let m = s.seal().unwrap();
    assert_eq!(m.values.len(), before - 1);
    assert_eq!(m.values.iter().filter(|v| v.ty == Ty::Effect).count(), 1);
}

/// DXBC checksum keys (container bytes 4..12, LE), as in the corpus-gate manifests.
const CFG_WITNESSES: &[u64] = &[
    0x2861_6033_c059_1abd,
    0x42b7_0240_b17e_9bb1,
    0xca01_9a17_640e_f211,
    0x68d5_23c2_5e3b_67c0,
    0x45b5_b317_ef61_407f,
    0x08fe_362c_a739_391c,
    0x9564_f8db_9c8c_0e01,
    0xd5ba_b602_364d_1b93,
    0x341d_28d5_9d56_1a77,
    0x01e3_1102_e583_1252,
    0xbc05_6e2b_18ae_f234,
    0xca97_376c_3625_c635,
    0xb974_7511_5396_66bf,
];

/// Corpus programs whose DXBC checksum key is in `ids` (all when empty).
fn corpus_programs(ids: &[u64]) -> Option<Vec<(u64, NativeProgram)>> {
    let path = std::env::var("TEST_CORPUS").unwrap_or_else(|_| {
        format!("{}/.cache/vesuvite/cache/pipelines/created-shaders.bin", std::env::var("HOME").expect("HOME or TEST_CORPUS names the corpus"))
    });
    let data = std::fs::read(path).ok()?;
    let mut out = Vec::new();
    let mut off = 8;
    while off + 4 <= data.len() {
        let len = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
        let rec = &data[off + 4..(off + 4 + len).min(data.len())];
        off += 4 + len;
        let Some(key) = rec.get(4..12) else { continue };
        let id = u64::from_le_bytes(key.try_into().unwrap());
        if !ids.is_empty() && !ids.contains(&id) || out.iter().any(|(i, _)| *i == id) {
            continue;
        }
        let Ok(c) = crate::dxbc::Container::parse(rec) else {
            continue;
        };
        let Some(dxil) = c.part(crate::dxbc::FourCC::DXIL) else {
            continue;
        };
        for p in crate::native_programs(dxil.data).unwrap_or_default() {
            if matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
            ) {
                out.push((id, p));
            }
        }
    }
    Some(out)
}

/// The driver's stages one by one, printing each stage's wall time and the IR size after it.
fn phases(p: &NativeProgram) {
    use super::super::super::contracts::{IrPass, WavePlan};
    let size = |m: &Module| {
        let phis = m
            .values
            .iter()
            .filter(|v| matches!(v.op, Op::Phi(_)))
            .count();
        format!(
            "blocks={} values={} phis={phis}",
            m.blocks.len(),
            m.values.len()
        )
    };
    let stage = |name: &str, t: std::time::Instant, what: String| {
        eprintln!("    {name:9} {:>10.1?} {what}", t.elapsed());
    };
    let code = gfx10::decode(&p.code).unwrap();
    let o = options();
    let raw = LiftInput {
        container: &[],
        native: p,
        instructions: &code,
        options: &o,
    };
    let t = std::time::Instant::now();
    let guest = Lifter::blank(p, &code).and_then(|mut l| l.guest_blocks());
    if let Ok((guest, _, _)) = guest
        && let Ok(layout) = regions::structure(&guest)
    {
        let sets = layout
            .blocks
            .iter()
            .filter(|b| matches!(b.kind, Kind::Set(_)))
            .count();
        let what = format!(
            "guest={} layout={} sets={sets}",
            guest.len(),
            layout.blocks.len()
        );
        stage("structure", t, what);
    }
    macro_rules! run {
        ($name:literal, $e:expr) => {{
            let t = std::time::Instant::now();
            match $e {
                Ok(x) => (t, x),
                Err(e) => return stage($name, t, format!("{e:?}")),
            }
        }};
    }
    let (t, s) = run!("lift_cfg", LiftCfg.lift(&raw, ()));
    stage("lift_cfg", t, size(s.module()));
    let (t, s) = run!("lift_alu", super::super::super::lift_alu::LiftAlu.lift(&raw, s));
    stage("lift_alu", t, size(s.module()));
    let (t, s) = run!("lift_mem", super::super::super::lift_mem::LiftMem.lift(&raw, s));
    stage("lift_mem", t, size(s.module()));
    let (t, s) = run!("lift_io", super::super::super::lift_io::LiftIo.lift(&raw, s));
    let io = super::super::super::lift_io::reflect(&raw).unwrap();
    stage("lift_io", t, size(s.module()));
    let (t, mut m) = run!("seal", s.seal());
    m.interface = io.interface(p);
    stage("seal", t, size(&m));
    let opt = super::super::super::opt::Optimize { optional: true };
    let (t, ()) = run!("opt", opt.run(&mut m));
    stage("opt", t, size(&m));
    let bind = super::super::super::lift_mem::Bind { native: p };
    let (t, ()) = run!("bind", bind.run(&mut m));
    stage("bind", t, size(&m));
    let (t, plan) = run!("wave", WavePlan::lower(&super::super::super::wave::Wave, m, o));
    stage("wave", t, size(plan.module()));
    let mut val = None;
    let (t, out) = run!(
        "emit",
        plan.emit_validated(&super::super::super::emit_spirv::Emitter, |w, env| {
            let t = std::time::Instant::now();
            let r = crate::spirv_val::validate_words(w, env.as_str());
            val = Some((t.elapsed(), w.len()));
            Some(r)
        })
    );
    let (vt, words) = val.unwrap_or_default();
    stage("emit+val", t, format!("words={words} spirv-val={vt:.1?}"));
    drop(out);
}

/// `TEST_CFG_DUMP=1` also prints each witness's control instructions; `TEST_CFG_FULL=1` runs the whole pipeline; `TEST_CFG_PHASES=1` times each stage.
#[test]
#[ignore = "needs the local created-shaders.bin corpus"]
fn corpus_cfg_witnesses_structure() {
    let all = std::env::var("TEST_CFG_ALL").ok().and_then(|s| s.parse::<usize>().ok());
    let ids: Vec<u64> = std::env::var("TEST_CFG_IDS")
        .map(|v| v.split(',').filter_map(|h| u64::from_str_radix(h, 16).ok()).collect())
        .unwrap_or_else(|_| CFG_WITNESSES.to_vec());
    let Some(mut progs) = corpus_programs(if all.is_some() { &[] } else { &ids }) else {
        return;
    };
    let dump = std::env::var_os("TEST_CFG_DUMP").is_some();
    let full = std::env::var_os("TEST_CFG_FULL").is_some();
    let mut failed = Vec::new();
    if let Some(n) = all {
        progs.truncate(n);
    }
    for (id, p) in &progs {
        let Ok(code) = gfx10::decode(&p.code) else {
            continue;
        };
        if dump && let Ok(mut l) = Lifter::blank(p, &code) {
            let (guest, ranges, _) = l.guest_blocks().unwrap();
            for (b, g) in guest.iter().enumerate() {
                let at = code[ranges[b].start].offset;
                eprintln!("    b{b} @{at:x} {:?} t={}", g.term, g.terminal);
            }
        }
        let t0 = std::time::Instant::now();
        if all.is_some() {
            eprintln!("start {id:016x}");
        }
        let r = lift(p);
        let took = t0.elapsed();
        if took.as_millis() > 200 {
            eprintln!("slow {id:016x} {took:?}");
        }
        let verdict = match &r {
            Ok(s) => format!("lifted {} blocks in {took:?}", s.module.blocks.len()),
            Err(e) => format!("{e:?}"),
        };
        eprintln!("{id:016x} {:?} w64={} {verdict}", p.stage, p.wave64);
        if std::env::var_os("TEST_CFG_PHASES").is_some() {
            phases(p);
        }
        if full && r.is_ok() {
            let (guest, _, _) = Lifter::blank(p, &code).unwrap().guest_blocks().unwrap();
            let l = Lifter::new(p, &code).unwrap();
            check_dispatch_routes(&l, &guest);
            drop(l);
            let t1 = std::time::Instant::now();
            let out = super::super::super::driver::translate(&[], p, options(), 0);
            let verdict = match &out {
                Ok(o) => format!("emitted {} words", o.view().words.len()),
                Err(e) => format!("{e:?}"),
            };
            eprintln!("    full {:?}: {verdict}", t1.elapsed());
        }
        if let Err(V2Error::Refused(r)) = &r
            && r.phase == Phase::Structure
        {
            failed.push((*id, r.obligation));
        }
    }
    assert!(failed.is_empty(), "{failed:x?}");
}
