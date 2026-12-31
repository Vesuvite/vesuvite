use super::*;

/// Wave 4G-2 corpus witnesses by DXBC checksum (container bytes 4..12), with the obligation each one refused before.
const MEM_WITNESSES: &[(u64, &str)] = &[
    (0x61b2_396e_15dc_3760, "typed buffer access with a byte offset"),
    (0x964b_d017_5f9c_71ef, "typed buffer access with a byte offset"),
    (0x3cd0_c3e6_9a11_0678, "descriptor register holds data"),
    (0xa9fc_4c27_ed93_4784, "descriptor register holds data"),
    (0xc312_c240_c8ca_1da6, "descriptor register holds data"),
    (0xfe10_3d34_823d_c505, "descriptor register holds data"),
    (0xcd39_6029_28dd_c3d6, "descriptor register holds data"),
    (0xc070_d00d_d9a3_d5ae, "structured index on a raw buffer view"),
    (0x89f9_b89a_256d_ad10, "structured index on a raw buffer view"),
    (0x0ca9_04e4_4284_2532, "structured index on a raw buffer view"),
    (0x54ca_81d9_7572_4f00, "structured index on a raw buffer view"),
    (0x34f2_ae18_2b6e_05bc, "memory result width differs from its registers"),
    (0x1c39_39a7_2c36_fe08, "s_getpc_b64 outside a far jump"),
    (0x010e_8c9c_dbf8_6495, "s_getpc_b64 outside a far jump"),
    (0x7f40_61ef_17b3_b545, "descriptor words used as data"),
    (0x08c5_7025_401f_97f0, "descriptor words used as data"),
    (0x11f2_0e64_179a_01ca, "descriptor words used as data"),
    (0x8fa0_bcb6_4efb_82f1, "descriptor words used as data"),
    (0x813f_229e_8d3e_5dcf, "descriptor register holds data"),
    (0xed19_31ba_ece0_ff65, "descriptor register holds data"),
    (0x61a1_0871_73e4_d304, "typed buffer access with a byte offset"),
    (0x2634_11b9_779e_c4f8, "typed buffer access with a byte offset"),
    (0xbd1a_59c0_3360_6128, "typed buffer access with a byte offset"),
    (0xfa39_763c_e67e_e6ee, "typed buffer access with a byte offset"),
    (0x8aa4_5f96_0dfb_79e1, "typed buffer access with a byte offset"),
    (0x2ece_66c2_8a71_e457, "formatted access through a root buffer address"),
    (0x23ab_12ff_9e63_1be5, "formatted access through a root buffer address"),
];

/// Every program of the corpus records whose DXBC checksum is in `ids` (all when empty), with its container.
fn corpus_programs(ids: &[u64]) -> Option<Vec<(u64, Vec<u8>, NativeProgram)>> {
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
        let Some(id) = rec.get(4..12).map(|b| u64::from_be_bytes(b.try_into().unwrap())) else {
            continue;
        };
        if !ids.is_empty() && (!ids.contains(&id) || out.iter().any(|(i, _, _)| *i == id)) {
            continue;
        }
        let Ok(c) = crate::Container::parse(rec) else {
            continue;
        };
        let Some(dxil) = c.part(crate::FourCC::DXIL) else {
            continue;
        };
        for p in crate::native_programs(dxil.data).unwrap_or_default() {
            out.push((id, rec.to_vec(), p));
        }
    }
    Some(out)
}

/// The real pipeline no longer refuses any witness with the obligation it refused before.
#[test]
#[ignore = "needs the local created-shaders.bin corpus"]
fn corpus_mem_witnesses_pass_their_obligation() {
    let ids: Vec<u64> = MEM_WITNESSES.iter().map(|w| w.0).collect();
    let Some(progs) = corpus_programs(&ids) else {
        return;
    };
    let o = options();
    let mut seen = Vec::new();
    let mut failed = Vec::new();
    for (id, rec, p) in &progs {
        let instructions = gfx10::decode(&p.code).unwrap();
        let r = super::super::super::driver::compile(&LiftInput {
            container: rec,
            native: p,
            instructions: &instructions,
            options: &o,
        });
        let got = match &r {
            Ok(_) => "translated",
            Err(V2Error::Refused(r)) => r.obligation,
            Err(_) => "error",
        };
        eprintln!("{id:016x} {:?} {got} {:.300}", p.stage, format!("{:?}", r.err()));
        let before = MEM_WITNESSES.iter().find(|w| w.0 == *id).map(|w| w.1);
        if before == Some(got) {
            failed.push((*id, got));
        }
        seen.push(*id);
    }
    assert_eq!(seen.len(), ids.len(), "every witness is in the corpus");
    assert!(failed.is_empty(), "{failed:x?}");
}

/// The gameplay witnesses that built a `V#` around a root descriptor translate without reading its address as user data.
#[test]
#[ignore = "needs the local created-shaders.bin corpus"]
fn corpus_root_vsharp_witnesses_read_no_root_user_data() {
    // Record keys of gate titles df4b2c7798c14c90, fd08d25a8c755b78, f0c7efd2aceb2aaa, dfafaf385b2f94e8.
    let ids = [0x2563_1bb4_7653_17b4, 0x543b_12ea_c834_07eb, 0x76eb_3493_5d04_3b51, 0x1f20_1561_1465_5c9b];
    let Some(progs) = corpus_programs(&ids) else {
        return;
    };
    let o = options();
    let mut seen = Vec::new();
    for (id, rec, p) in &progs {
        let instructions = gfx10::decode(&p.code).unwrap();
        let out = super::super::super::driver::compile(&LiftInput {
            container: rec,
            native: p,
            instructions: &instructions,
            options: &o,
        })
        .unwrap_or_else(|e| panic!("{id:016x} {:?}: {e:?}", p.stage));
        let r = &out.view().reflection;
        let roots = &r.push_plan.as_ref().unwrap().roots;
        assert!(roots.iter().any(|root| root.kind == vesuvite_gpu_abi::push_plan::RootKind::View), "{id:016x} {:?}: {roots:?}", p.stage);
        seen.push(*id);
    }
    assert!(ids.iter().all(|i| seen.contains(i)), "every witness is in the corpus: {seen:x?}");
}

/// Tally of corpus v2 outcomes; `TEST_MEM_TALLY_IDS` (hex, comma list) filters, `_LIMIT` caps, `_SHOW` prints ids for one obligation.
#[test]
#[ignore = "needs the local created-shaders.bin corpus"]
fn corpus_mem_obligation_tally() {
    let ids: Vec<u64> = std::env::var("TEST_MEM_TALLY_IDS")
        .unwrap_or_default()
        .split(',')
        .filter_map(|s| u64::from_str_radix(s.trim(), 16).ok())
        .collect();
    let Some(progs) = corpus_programs(&ids) else {
        return;
    };
    let limit = std::env::var("TEST_MEM_TALLY_LIMIT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(usize::MAX);
    let show = std::env::var("TEST_MEM_TALLY_SHOW").ok();
    let o = options();
    let mut tally: HashMap<String, usize> = HashMap::new();
    for (id, rec, p) in progs.iter().take(limit) {
        let Ok(instructions) = gfx10::decode(&p.code) else {
            *tally.entry("decode".into()).or_default() += 1;
            continue;
        };
        let started = std::time::Instant::now();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            super::super::super::driver::compile(&LiftInput {
                container: rec,
                native: p,
                instructions: &instructions,
                options: &o,
            })
            .map(|_| ())
        }));
        let at = match &r {
            Ok(Err(V2Error::Refused(r))) => r.offset,
            _ => None,
        };
        let inst = at
            .and_then(|o| instructions.iter().find(|i| i.offset == o))
            .map(|i| i.text(p.wave64))
            .unwrap_or_default();
        let key = match r {
            Ok(Ok(())) => "translated".to_string(),
            Ok(Err(V2Error::Refused(r))) => format!("{:?}: {}", r.phase, r.obligation),
            Ok(Err(e)) => format!("error {e:?}").chars().take(160).collect(),
            Err(_) => "panic".to_string(),
        };
        if show.as_deref().is_some_and(|s| key.contains(s)) {
            eprintln!("{id:016x} {:?} {key} @ {inst}", p.stage);
            if std::env::var_os("TEST_MEM_TALLY_DISASM").is_some() {
                for i in &instructions {
                    eprintln!("  {:5x}: {}", i.offset, i.text(p.wave64));
                }
                eprintln!("  code {} bytes, layout {:?}", p.code.len(), p.layout);
            }
        }
        if started.elapsed().as_secs() >= 5 {
            eprintln!("slow {id:016x} {:?} {:?} {key}", p.stage, started.elapsed());
        }
        *tally.entry(key).or_default() += 1;
    }
    let mut rows: Vec<_> = tally.into_iter().collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.1));
    for (k, n) in rows {
        eprintln!("{n:6} {k}");
    }
}


fn table_param(user_data: u8, slot: u8) -> RootParam {
    RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data, slot }
}

/// Entry 0 of that table, a buffer the program writes: nobody writes a root view.
fn written_entry(user_data: u8, slot: u8) -> UsedResource {
    UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 8, user_data, slot }
}

/// A CS whose `V#` wraps root UAV `u0` (user data 0-1) as the corpus does: `s_or_b32 s9, s1, stride << 16`, constant records and flags;
/// it writes to entry 0 of the table at `s2`.
fn root_vsharp_cs(wave64: bool, dword3: u32, stride: u32) -> NativeProgram {
    const LIT: u32 = 255;
    let sop1 = |op: u32, dst: u32, src: u32| 0xBE80_0000 | dst << 16 | op << 8 | src;
    let sop2 = |op: u32, dst: u32, a: u32, b: u32| 0x8000_0000 | op << 23 | dst << 16 | b << 8 | a;
    let mut words = vec![
        sop1(3, 8, 0),
        sop2(0x10, 9, 1, LIT),
        stride << 16,
        sop1(3, 10, LIT),
        64,
        sop1(3, 11, LIT),
        dword3,
    ];
    words.extend(smem(8, 12, 8, 0, NULL));
    words.push(0xBF8C_C07F);
    words.push(0x7E00_0000 | 2 << 17 | 1 << 9 | 12);
    words.extend(mubuf(0x0c, false, true, 0, 0, 1, 8));
    words.push(0xBF8C_3F70);
    words.push(sop1(3, 3, 128));
    words.extend(smem(2, 20, 2, 0, NULL));
    words.push(0xBF8C_C07F);
    words.extend(mubuf(0x1c, true, false, 0, 0, 1, 20));
    words.extend(mubuf(0x1c, true, false, 4, 0, 2, 20));
    words.push(0xBF81_0000);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }, table_param(2, 1)],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }, written_entry(2, 1)],
        io: crate::StageIo::Cs(crate::ComputeIo {
            rsrc2: 3 << 1,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// df4b2c7798c14c90/fd08d25a8c755b78: the host binds a root descriptor as a buffer and never fills its address
/// into user data, so a `V#` built around it must not read d0/d1 as push constants (a null check on them killed every load).
#[test]
fn root_vsharp_never_reads_the_root_address_as_user_data() {
    for wave64 in [false, true] {
        for dword3 in [0x3101_4fac, 0x1101_4fac, 0x0101_4fac] {
            let n = root_vsharp_cs(wave64, dword3, 4);
            let out = super::super::super::driver::translate(&[], &n, options(), 0)
                .unwrap_or_else(|e| panic!("w64={wave64} d3={dword3:#x}: {e:?}"));
            let enc = out.view();
            let r = &enc.reflection;
            let root = r.push_plan.as_ref().unwrap().root(0).expect("the root view's address is pushed");
            assert_eq!(root.kind, vesuvite_gpu_abi::push_plan::RootKind::View, "w64={wave64} d3={dword3:#x}");
            crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
        }
    }
}

/// The stride is the constant OR-ed over the root's high word; nothing the lift adds reads d0 or d1.
#[test]
fn root_vsharp_stride_comes_from_the_or_constant() {
    let mut m = one_block();
    let n = m.values.len() as u32;
    m.values.extend([
        v(Ty::U32, Op::Bits(12 << 16)),
        v(Ty::U32, Op::Int(IntOp::Or, Args::new(&[ValueId(6), ValueId(n)]))),
        v(
            Ty::V(Scalar::U32, 4),
            Op::Compose(vec![ValueId(5), ValueId(n + 1), ValueId(8), ValueId(3)]),
        ),
    ]);
    m.blocks[0].instructions.extend((n..n + 3).map(ValueId));
    let vsharp = ValueId(n + 2);
    let load = mubuf(0x0c, false, true, 0, 12, 30, 8);
    let (s, _) = build(m, vec![site(&load, &[(role::BASE, vsharp), (role::addr(0), ValueId(12))], ValueId(1))]);
    let s = lift(s).unwrap();
    let m = s.module();
    for (i, x) in m.values.iter().enumerate().skip(n as usize + 3) {
        let reads: Vec<ValueId> = x.op.operands().collect();
        assert!(!reads.contains(&ValueId(5)) && !reads.contains(&ValueId(n + 1)), "v{i} {:?} reads the root address", x.op);
        if reads.contains(&vsharp) {
            assert!(matches!(x.op, Op::Extract { index: 2, .. }), "v{i} {:?}: only records leave the V#", x.op);
        }
    }
    let twelve = |x: ValueId| matches!(m.values[x.index()].op, Op::Bits(12));
    assert!(
        m.values.iter().any(|x| matches!(&x.op, Op::Int(IntOp::Mul, a) if a.as_slice().iter().any(|&y| twelve(y)))),
        "the element offset scales by the constant stride"
    );
    let mut m = one_block();
    let n = m.values.len() as u32;
    m.values.extend([
        v(Ty::U32, Op::Bits(12 << 16)),
        v(Ty::U32, Op::Int(IntOp::Or, Args::new(&[ValueId(11), ValueId(n)]))),
        v(
            Ty::V(Scalar::U32, 4),
            Op::Compose(vec![ValueId(5), ValueId(n + 1), ValueId(8), ValueId(3)]),
        ),
    ]);
    m.blocks[0].instructions.extend((n..n + 3).map(ValueId));
    let (s, _) = build(m, vec![site(&load, &[(role::BASE, ValueId(n + 2)), (role::addr(0), ValueId(12))], ValueId(1))]);
    assert!(lift(s).is_err(), "dword 1 over s5 is not the root's high word");
}

const GLOBAL_STORE_DWORD: u32 = 0x1c;
const GLOBAL_LOAD_DWORD: u32 = 0x0c;
const GLOBAL_ATOMIC_ADD: u32 = 0x32;

/// `global_*` of `vdata` at `vaddr` + `offset` from `saddr` (an SGPR pair).
fn global(op: u32, vdata: u32, vaddr: u32, saddr: u32, offset: i32, glc: bool) -> [u32; 2] {
    let data = if matches!(op, 0x08..=0x0f | 0x20..=0x25) { vdata << 24 } else { vdata << 8 };
    let ret = if op == GLOBAL_ATOMIC_ADD && glc { vdata << 24 } else { 0 };
    [0x37 << 26 | op << 18 | 2 << 14 | u32::from(glc) << 16 | (offset as u32) & 0xfff, data | ret | saddr << 16 | vaddr]
}

/// The oracle container's root layout: `root` at user data 0 (one SGPR), root UAV slot 1 at `s[4:5]`, root CBV slot 2 at `s[6:7]`,
/// table slot 3 at `s2`.
fn oracle_layout(root: RootType, words: &[u32], wave64: bool) -> NativeProgram {
    let param = |root, sgprs, user_data, slot| RootParam { root, table_offset_dwords: 0, sgprs, base_register: 0, user_data, slot };
    let used = |kind, user_data, slot| UsedResource {
        kind, root: RootType::Descriptor, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 0, user_data, slot,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 40,
        layout: vec![param(root, 1, 0, 0), param(RootType::Descriptor, 2, 4, 1), param(RootType::Descriptor, 2, 6, 2), table_param(2, 3)],
        used: vec![used(ResourceType::Uav, 4, 1), used(ResourceType::Cbv, 6, 2), written_entry(2, 3)],
        io: crate::StageIo::Cs(crate::ComputeIo { rsrc2: 8 << 1, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

const V_MOV_LIT: u32 = 0x7E00_0000 | 1 << 9 | 255;
const WAITCNT_0: u32 = 0xBF8C_0000;

/// `v1 = lane & 63`, `v14 = lane * 4`: the oracle `K` prologue.
fn oracle_prologue() -> Vec<u32> {
    let vop2 = |op: u32, vdst: u32, src0: u32, vsrc1: u32| op << 25 | vdst << 17 | vsrc1 << 9 | src0;
    vec![vop2(0x1b, 1, 128 + 63, 0), vop2(0x1a, 14, 128 + 2, 0)]
}

/// `v15 = v14 + 4096; global_store_dword v15, v<data>, s[4:5]`: the oracle `K::store` through root UAV slot 1.
fn oracle_store(data: u32) -> Vec<u32> {
    let mut w = vec![0x25 << 25 | 15 << 17 | 14 << 9 | 255, 4096];
    w.extend(global(GLOBAL_STORE_DWORD, data, 15, 4, 0, false));
    w
}

/// [`oracle_store`] as it can ship: into entry 0 of the table at `s2`, by its `V#` in `s[40:43]`; `op` is the MUBUF store.
fn table_store(op: u32, data: u32) -> Vec<u32> {
    let mut w = vec![0x25 << 25 | 15 << 17 | 14 << 9 | 255, 4096, 0xBE80_0000 | 3 << 16 | 3 << 8 | 128];
    w.extend(smem(2, 40, 2, 0, NULL));
    w.push(WAITCNT_0);
    w.extend(mubuf(op, true, false, 0, 15, data, 40));
    w
}

/// fuzz `loaded_buffer`: entry `lane & 3` of root `root` (`s0`, high word `s1 = 0`) fetched by `s_load_dwordx4` at a
/// `readfirstlane` byte offset under each entry's lane mask, read by `buffer_load_dword`, stored through root UAV `s[4:5]`.
fn loaded_table_cs(root: RootType, wave64: bool) -> NativeProgram {
    let vop2 = |op: u32, vdst: u32, src0: u32, vsrc1: u32| op << 25 | vdst << 17 | vsrc1 << 9 | src0;
    let sop1 = |op: u32, dst: u32, src: u32| 0xBE80_0000 | dst << 16 | op << 8 | src;
    let mut w = oracle_prologue();
    w.extend([vop2(0x1b, 20, 128 + 3, 1), vop2(0x1a, 21, 128 + 5, 20), sop1(3, 1, 128), V_MOV_LIT | 32 << 17, 0xfeed_beef]);
    let offset = if root == RootType::ResourceHeap { 256 } else { 0 };
    for entry in 0..4 {
        w.push(0x7C00_0000 | 0xc2 << 17 | 20 << 9 | (128 + entry));
        w.push(sop1(0x24, 20, 106));
        w.push(0x7E00_0000 | 22 << 17 | 2 << 9 | 277);
        w.extend(smem(2, 16, 0, offset, 22));
        w.push(WAITCNT_0);
        w.extend([0x38 << 26 | 0x0c << 18 | 1 << 12, 128 << 24 | (16 / 4) << 16 | 32 << 8 | 14]);
        w.push(WAITCNT_0);
        w.push(sop1(4, 126, 20));
    }
    w.extend(table_store(0x1c, 32));
    w.push(0xBF81_0000);
    oracle_layout(root, &w, wave64)
}

fn host_options(width: Width) -> V2Options {
    crate::v2::wave::build::options(crate::v2::wave::build::caps(width, true))
}

/// Translate `n` at both host widths; a root view's address read as data would be refused.
fn translate_both_widths(n: &NativeProgram, what: &str) {
    for width in [Width::W32, Width::W64] {
        let o = host_options(width);
        let out = super::super::super::driver::translate(&[], n, o, 0).unwrap_or_else(|e| panic!("{what} {width:?}: {e:?}"));
        let enc = out.view();
        let r = &enc.reflection;
        let plan = r.push_plan.as_ref().unwrap();
        assert!(plan.place(3, 0, vesuvite_gpu_abi::push_plan::Kind::Slot).is_some(), "{what} {width:?}: the store goes to entry 0 of table 3: {:?}", plan.words);
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap_or_else(|e| panic!("{what} {width:?}: {e}"));
        }
    }
}

const WRITTEN_ROOT: &str = "records: root view that is written";

/// What lifts but has no form under records is refused by name at both host widths.
fn refused_both_widths(n: &NativeProgram, why: &str) {
    for width in [Width::W32, Width::W64] {
        match super::super::super::driver::translate(&[], n, host_options(width), 0) {
            Err(V2Error::Refused(r)) => assert_eq!(r.obligation, why, "{width:?}"),
            other => panic!("{width:?}: {:?}", other.map(|_| ())),
        }
    }
}

/// fuzz `oracle_loaded_table_descriptors` / `oracle_loaded_resource_heap`.
#[test]
fn loaded_heap_descriptors_translate_and_computed_table_entries_are_refused() {
    translate_both_widths(&loaded_table_cs(RootType::ResourceHeap, true), "ResourceHeap");
    refused_both_widths(&loaded_table_cs(RootType::Table, true), "records: table entry at a computed index");
}

/// fuzz `oracle_vector_descriptor_load`: a V# taken by `readfirstlane` from a `buffer_load_dwordx4` refuses with v1's reason.
#[test]
fn descriptor_read_from_the_first_lane_of_a_buffer_load_refuses_as_v1() {
    let vop2 = |op: u32, vdst: u32, src0: u32, vsrc1: u32| op << 25 | vdst << 17 | vsrc1 << 9 | src0;
    let sop1 = |op: u32, dst: u32, src: u32| 0xBE80_0000 | dst << 16 | op << 8 | src;
    let sop2 = |op: u32, dst: u32, a: u32, b: u32| 0x8000_0000 | op << 23 | dst << 16 | b << 8 | a;
    let mut w = oracle_prologue();
    w.extend([vop2(0x1b, 20, 128 + 3, 1), vop2(0x1a, 21, 128 + 5, 20)]);
    w.extend([sop2(0, 12, 4, 255), 0, sop2(4, 13, 5, 128), sop1(3, 14, 255), 128, sop1(3, 15, 255), 0x3101_4fac]);
    w.extend([0x38 << 26 | 0x0e << 18 | 1 << 12, 128 << 24 | (12 / 4) << 16 | 24 << 8 | 21, WAITCNT_0]);
    w.extend([V_MOV_LIT | 32 << 17, 0xfeed_beef]);
    for entry in 0..4 {
        w.push(0x7C00_0000 | 0xc2 << 17 | 20 << 9 | (128 + entry));
        w.push(sop1(0x24, 20, 106));
        w.extend((0..4).map(|i| 0x7E00_0000 | (16 + i) << 17 | 2 << 9 | (256 + 24 + i)));
        w.extend([0x38 << 26 | 0x0c << 18 | 1 << 12, 128 << 24 | (16 / 4) << 16 | 32 << 8 | 14, WAITCNT_0]);
        w.push(sop1(4, 126, 20));
    }
    w.extend(oracle_store(32));
    w.push(ENDPGM);
    let n = oracle_layout(RootType::Constants, &w, true);
    for width in [Width::W32, Width::W64] {
        match super::super::super::driver::translate(&[], &n, host_options(width), 0) {
            Err(V2Error::Refused(r)) => {
                assert_eq!(r.obligation, "a descriptor read from the first lane of a buffer load", "{width:?}");
            }
            other => panic!("{width:?}: {:?}", other.map(|_| ())),
        }
    }
}

fn lift_program(n: &NativeProgram) -> Result<Module, V2Error> {
    let instructions = gfx10::decode(&n.code)?;
    let o = options();
    let raw = LiftInput { container: &[], native: n, instructions: &instructions, options: &o };
    let s = super::super::super::lift_cfg::LiftCfg.lift(&raw, ())?;
    let s = super::super::super::lift_alu::LiftAlu.lift(&raw, s)?;
    LiftMem.lift(&raw, s)?.seal()
}

/// fuzz `oracle_*` output stores: GLOBAL through `saddr` = root UAV `s[4:5]` is a raw access to that root's host BDA
/// (`root_va + 96 + 16 * slot`), bounded by its host range, never `s[4:5]` read as push constants (left 0 by the host,
/// whose null check then dropped every store); a `saddr` from a constants root stays a raw pointer.
#[test]
fn global_through_a_root_descriptor_saddr_is_a_root_buffer_access() {
    let mut w = oracle_prologue();
    w.extend([V_MOV_LIT | 32 << 17, 5]);
    w.extend(global(GLOBAL_LOAD_DWORD, 33, 14, 4, -8, false));
    w.extend(global(GLOBAL_ATOMIC_ADD, 32, 14, 4, 0, true));
    w.push(WAITCNT_0);
    w.extend(oracle_store(33));
    w.extend([V_MOV_LIT | 34 << 17, 0]);
    w.extend(global(GLOBAL_STORE_DWORD, 32, 14, 0, 0, false));
    w.push(ENDPGM);
    let mut n = oracle_layout(RootType::Constants, &w, true);
    n.layout[0].sgprs = 2;
    let m = lift_program(&n).unwrap();
    m.verify().unwrap();
    let accesses = mems(&m);
    assert_eq!(accesses.len(), 4);
    let (roots, raw) = accesses.split_at(3);
    for (_, a) in roots {
        assert_eq!(a.space, MemSpace::Buffer, "{:?}", a.op);
        let (p, _) = desc_of(&m, a.descriptor.unwrap());
        assert_eq!(p, ResourceProvenance::Root { slot: 1, kind: ResourceType::Uav }, "{:?}", a.op);
    }
    assert_eq!((raw[0].1.space, matches!(raw[0].1.address, Address::Pointer { .. })), (MemSpace::Global, true));
    let load = &roots[0].1;
    let Address::Offset { offset: Some(byte), index: None, soffset: None, constant: 0 } = load.address else {
        panic!("{:?}", load.address)
    };
    let Op::Int(IntOp::Add, args) = op(&m, byte) else { panic!("{:?}", op(&m, byte)) };
    assert_eq!(*op(&m, args.as_slice()[1]), Op::Bits(u64::from(-8i32 as u32)));
    let fits = load.guard.expect("a negative instruction offset is guarded");
    let lane = m.values.iter().position(|x| matches!(x.op, Op::Sys(SysValue::LocalId(0)))).unwrap();
    let at_lane = |l: u128| eval(&m, &HashMap::from([(ValueId(lane as u32), l)]), fits);
    assert_eq!(at_lane(2), 1, "v14 = 8: 8 - 8 is the root view's first byte");
    assert_eq!(at_lane(1), 0, "v14 = 4: below the root view");
    assert!(roots[1].1.guard.is_none(), "an undisplaced access needs only the host range");
    refused_both_widths(&n, WRITTEN_ROOT);
}

/// oracle case 5 S3 (and case 4/6): `s_buffer_load_dword` through an `OOB_SELECT = 0`, stride-0 V# over root CBV `s[6:7]`
/// (`dword3 = 0x27fac`) reads the dword at `byte & !3`, zero only when that dword starts at or past `NUM_RECORDS`.
#[test]
fn s_buffer_load_through_a_root_view_drops_the_low_address_bits_and_ignores_oob_select() {
    let sop1 = |op: u32, dst: u32, src: u32| 0xBE80_0000 | dst << 16 | op << 8 | src;
    let bytes = [4 * 17 + 1, 0xff, 0x100, 0xfd];
    let mut w = oracle_prologue();
    w.extend([sop1(3, 12, 6), sop1(3, 13, 7), sop1(3, 14, 255), 0x100, sop1(3, 15, 255), 0x27fac]);
    for (i, &b) in bytes.iter().enumerate() {
        w.extend(smem(8, 20 + i as u32, 12, b, NULL));
    }
    w.push(WAITCNT_0);
    for i in 0..bytes.len() as u32 {
        w.push(0x7E00_0000 | 33 << 17 | 1 << 9 | (20 + i));
        w.extend(oracle_store(33));
    }
    w.push(ENDPGM);
    let n = oracle_layout(RootType::Constants, &w, true);
    let m = lift_program(&n).unwrap();
    m.verify().unwrap();
    let env: HashMap<ValueId, u128> = (m.values.iter().enumerate())
        .filter(|(_, v)| matches!(v.op, Op::Input(_)))
        .map(|(i, _)| (ValueId(i as u32), 0))
        .collect();
    let loads: Vec<_> = mems(&m).into_iter().filter(|(_, a)| a.space == MemSpace::Scalar).collect();
    assert_eq!(loads.len(), bytes.len());
    for ((_, a), (b, want)) in loads.iter().zip([(0x44, 1), (0xfc, 1), (0x100, 0), (0xfc, 1)]) {
        let Address::Offset { offset: Some(byte), index: None, soffset: None, constant: 0 } = a.address else {
            panic!("{:?}", a.address)
        };
        assert_eq!(eval(&m, &env, byte), b);
        assert_eq!(eval(&m, &env, a.guard.unwrap()), want, "dword at {b:#x} of 0x100 records");
    }
    refused_both_widths(&n, "records: root view used as constants");
}

/// oracle case 5 S3 root-pointer forms: an `s_load` whose base is root CBV `s[6:7]` (bare, displaced by a carried
/// constant, or with an `soffset`) refuses as v1 does; the host never fills a root descriptor's address into user data.
#[test]
fn s_load_through_a_root_descriptor_address_refuses_as_a_descriptor_read_as_data() {
    let sop1 = |op: u32, dst: u32, src: u32| 0xBE80_0000 | dst << 16 | op << 8 | src;
    let sop2 = |op: u32, dst: u32, a: u32, b: u32| 0x8000_0000 | op << 23 | dst << 16 | b << 8 | a;
    let forms: [Vec<u32>; 4] = [
        smem(0, 20, 6, 4 * 17 + 1, NULL).to_vec(),
        smem(1, 20, 6, 4 * 70 + 3, NULL).to_vec(),
        [sop2(0, 8, 6, 255), 5, sop2(4, 9, 7, 128)].into_iter().chain(smem(0, 20, 8, 4 * 90, NULL)).collect(),
        [sop1(3, 25, 255), 4 * 7 + 2].into_iter().chain(smem(0, 20, 6, 4 * 100, 25)).collect(),
    ];
    for (i, form) in forms.iter().enumerate() {
        let mut w = oracle_prologue();
        w.extend(form);
        w.push(WAITCNT_0);
        w.push(0x7E00_0000 | 33 << 17 | 1 << 9 | 20);
        w.extend(oracle_store(33));
        w.push(ENDPGM);
        let n = oracle_layout(RootType::Constants, &w, true);
        match lift_program(&n) {
            Err(V2Error::Refused(r)) => assert_eq!(r.obligation, "a descriptor word read as data", "form {i}"),
            other => panic!("form {i}: {:?}", other.map(|_| ())),
        }
    }
}

/// oracle case 5 S1 global forms: `saddr = root UAV s[4:5] + P` with `s_addc_u32 hi, -1` for a negative `P` is the root
/// buffer at a 64-bit displacement `P` (sign-extended), so `voffset + P + inst` lands back inside the view.
#[test]
fn global_through_a_sign_extended_root_displacement_translates_and_bounds_in_64_bits() {
    let sop2 = |op: u32, dst: u32, a: u32, b: u32| 0x8000_0000 | op << 23 | dst << 16 | b << 8 | a;
    let neg1 = 193;
    for (p, voff, inst) in [(0xf000_0000u32, 0x1000_0050u32, -16i32), (0xffff_ffc0, 0x80, -0x20), (0x100, 0, -0x100)] {
        let hi = if (p as i32) < 0 { neg1 } else { 128 };
        let mut w = oracle_prologue();
        w.extend([sop2(0, 8, 4, 255), p, sop2(4, 9, 5, hi)]);
        w.extend([0x25 << 25 | 31 << 17 | 14 << 9 | 255, voff]);
        w.extend(global(GLOBAL_LOAD_DWORD, 30, 31, 8, inst, false));
        w.push(WAITCNT_0);
        w.extend(table_store(0x1c, 30));
        w.push(ENDPGM);
        let n = oracle_layout(RootType::Constants, &w, true);
        let m = lift_program(&n).unwrap_or_else(|e| panic!("P={p:#x}: {e:?}"));
        let (_, load) = mems(&m).into_iter().find(|(_, a)| a.op == MemOp::Load).unwrap();
        assert_eq!(load.space, MemSpace::Buffer, "P={p:#x}");
        let lane = m.values.iter().position(|x| matches!(x.op, Op::Sys(SysValue::LocalId(0)))).unwrap();
        match load.guard {
            None => assert_eq!(i64::from(p as i32) + i64::from(inst), 0, "only a net-zero displacement is unguarded"),
            Some(g) => assert_eq!(eval(&m, &HashMap::from([(ValueId(lane as u32), 0)]), g), 1, "P={p:#x}: voffset + P + inst is in the view"),
        }
        translate_both_widths(&n, &format!("S1 P={p:#x}"));
    }
}

/// oracle case 5 S1 slot 3 `buffer: P=+0x40`: a V# over root UAV `s[4:5] + 0x40` with stride 0 and `dword3 = 0x27fac`
/// (`RESOURCE_LEVEL = 0`, legacy) is a raw view bounded by `NUM_RECORDS`; its `OOB_SELECT = 0` bits once zeroed every lane.
#[test]
fn legacy_resource_level_root_view_without_stride_is_raw() {
    let sop1 = |op: u32, dst: u32, src: u32| 0xBE80_0000 | dst << 16 | op << 8 | src;
    let sop2 = |op: u32, dst: u32, a: u32, b: u32| 0x8000_0000 | op << 23 | dst << 16 | b << 8 | a;
    for (soff, inst) in [(0u32, 0u32), (0x100, 0x6c0)] {
        let mut w = oracle_prologue();
        w.extend([sop2(0, 12, 4, 255), 0x40, sop2(4, 13, 5, 128)]);
        w.extend([sop1(3, 14, 255), u32::MAX, sop1(3, 15, 255), 0x0002_7fac, sop1(3, 16, 255), soff]);
        w.extend([0x25 << 25 | 33 << 17 | 14 << 9 | 255, 0]);
        w.extend(with_soffset(mubuf(0x0c, true, false, inst, 33, 30, 12), 16));
        w.push(WAITCNT_0);
        w.extend(table_store(0x1c, 30));
        w.push(ENDPGM);
        let n = oracle_layout(RootType::Constants, &w, true);
        let m = lift_program(&n).unwrap();
        let (_, load) = mems(&m).into_iter().find(|(_, a)| a.op == MemOp::Load).unwrap();
        let mut env: HashMap<ValueId, u128> = (m.values.iter().enumerate())
            .filter(|(_, v)| matches!(v.op, Op::Input(_)))
            .map(|(i, _)| (ValueId(i as u32), 0))
            .collect();
        let lane = m.values.iter().position(|x| matches!(x.op, Op::Sys(SysValue::LocalId(0)))).unwrap();
        for l in [0u128, 63] {
            env.insert(ValueId(lane as u32), l);
            assert_eq!(eval(&m, &env, load.guard.unwrap()), 1, "soffset {soff:#x} inst {inst:#x} lane {l}: in the raw view");
        }
        translate_both_widths(&n, &format!("S1 buffer soffset {soff:#x}"));
    }
}

/// `global_load_{u,s}byte`/`global_store_byte` and their d16 forms through root UAV `saddr` translate on both widths.
#[test]
fn global_byte_accesses_translate_end_to_end() {
    for load in [0x08, 0x09, 0x20, 0x21, 0x22, 0x23] {
        for store in [0x18, 0x19] {
            let mut w = oracle_prologue();
            w.extend([V_MOV_LIT | 30 << 17, 0xdead_beef]);
            w.extend(global(load, 30, 14, 4, 3, false));
            w.push(WAITCNT_0);
            w.extend(global(store, 30, 14, 4, 5, false));
            w.extend(oracle_store(30));
            w.push(ENDPGM);
            let n = oracle_layout(RootType::Constants, &w, true);
            refused_both_widths(&n, WRITTEN_ROOT);
            let m = lift_program(&n).unwrap_or_else(|e| panic!("load {load:#x} store {store:#x}: {e:?}"));
            let bytes = mems(&m).into_iter().filter(|(_, a)| a.flags.byte).count();
            assert_eq!(bytes, 2, "load {load:#x} store {store:#x}");
            let mut w = oracle_prologue();
            w.extend([V_MOV_LIT | 30 << 17, 0xdead_beef]);
            w.extend(global(load, 30, 14, 4, 3, false));
            w.push(WAITCNT_0);
            w.extend(table_store(store, 30));
            w.push(ENDPGM);
            translate_both_widths(&oracle_layout(RootType::Constants, &w, true), &format!("global load {load:#x} store {store:#x}"));
        }
    }
}
