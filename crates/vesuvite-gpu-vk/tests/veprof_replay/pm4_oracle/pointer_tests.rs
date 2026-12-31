use vesuvite_shader::native::{NativeProgram, StageIo};
use vesuvite_shader::{Container, FourCC, ResourceType, native_programs};

use super::super::super::catalog::{ShaderCatalog, discover_shader_catalog_path};
use super::super::program::launch_program;
use super::*;

const MOV_S5_0: u32 = 0xbe85_0380;
const ENDPGM: u32 = 0xbf81_0000;
const NULL: u32 = 125;

fn param(root: RootType, sgprs: u32, user_data: u8, slot: u8) -> RootParam {
    RootParam { root, table_offset_dwords: 0, sgprs, base_register: 0, user_data, slot }
}

/// A table in s2, a root descriptor in s[6:7] and two constants in s[8:9] of twelve user SGPRs.
fn addresses(code: &[u32]) -> Addresses {
    use vesuvite_shader::HwStage;
    use vesuvite_shader::native::ComputeIo;
    let launch = launch_program(NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![param(RootType::Table, 1, 2, 0), param(RootType::Descriptor, 2, 6, 1), param(RootType::Constants, 2, 8, 2)],
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo { rsrc2: 12 << 1, threads: [1; 3] }),
        code: code.iter().chain(&[ENDPGM]).flat_map(|w| w.to_le_bytes()).collect(),
    })
    .unwrap();
    Addresses::of(&launch).unwrap()
}

/// `s_load_dword`-family word pair: `op` 0 dword, 2 dwordx4, 8 buffer dword.
fn smem(op: u32, data: u32, base: u32, offset: u32, soffset: u32) -> [u32; 2] {
    [0xf400_0000 | op << 18 | data << 6 | base >> 1, soffset << 25 | offset]
}

fn code(parts: &[&[u32]]) -> Vec<u32> {
    parts.concat()
}

#[test]
fn table_loads_report_their_constant_extent_or_a_run_time_index() {
    let table = 0xbe84_0302; // s_mov_b32 s4, s2
    let a = addresses(&code(&[&[table, MOV_S5_0], &smem(2, 12, 4, 0x40, NULL), &[0x8004_a004], &smem(2, 16, 4, 0x60, NULL)]));
    assert_eq!(a.heaps[&2], BTreeSet::from([(0x40, 16), (0x80, 16)]), "s4 += 32 before the second");
    assert_eq!((a.unproven, a.user_reads), (vec![], BTreeSet::from([2])));

    // By a root constant in s8, and by s9 = s8 << 5; s4 += s9 before the load: either may leave the mapped entries and fault the iGPU.
    let added = [table, MOV_S5_0, 0x8f09_8508, 0x8004_0904];
    for (body, pc) in [(code(&[&added[..2], &smem(2, 12, 4, 0, 8)]), 8), (code(&[&added, &smem(2, 12, 4, 0, NULL)]), 16)] {
        let a = addresses(&body);
        assert_eq!((a.heaps, a.unproven), (BTreeMap::new(), vec![format!("s_load_dwordx4 at {pc:#x}: {RUN_TIME_HEAP}")]));
        assert_eq!(a.user_reads, BTreeSet::from([2, 8]), "the index is a root constant");
    }

    let a = addresses(&code(&[&[table], &smem(2, 12, 4, 0, NULL)]));
    assert_eq!(a.unproven, ["s_load_dwordx4 at 0x4: has an address of unknown origin"], "s5 is not zero");
}

#[test]
fn root_descriptor_accesses_are_bounded_only_at_constant_offsets() {
    // s[12:15] = { s6, s7 | stride 1, -1, format }.
    let vsharp: [u32; 6] = [0xbe8c_0306, 0x880d_ff07, 0x0001_0000, 0xbe8e_03c1, 0xbe8f_03ff, 0x1101_4fac];
    let at = |offset, soffset| smem(8, 16, 12, offset, soffset);
    let a = addresses(&code(&[&vsharp, &at(0x40, NULL), &at(8, NULL)]));
    assert_eq!((a.root_reach, a.unproven), (BTreeMap::from([(6, 0x44)]), vec![]));
    let a = addresses(&code(&[&smem(0, 16, 6, 0x10, NULL)]));
    assert_eq!((a.root_reach, a.unproven), (BTreeMap::from([(6, 0x14)]), vec![]), "a plain load through the pointer");
    let a = addresses(&code(&[&vsharp, &at(0, 8)]));
    assert!(a.unproven[0].starts_with("s_buffer_load_dword at 0x18: indexes a root descriptor"), "{:?}", a.unproven);
    let a = addresses(&code(&[&vsharp, &[0xe030_2000, 0x8003_0000]]));
    assert!(a.unproven[0].contains("indexes a root descriptor"), "{:?}", a.unproven);
}

#[test]
fn descriptors_keep_their_origin_through_selects_and_nulls_and_nothing_else_counts() {
    let load = |data| smem(2, data, 4, 0, NULL);
    let read = |rsrc: u32| [0xe030_2000, 0x8000_0000 | rsrc >> 2 << 16];
    let head = [0xbe84_0302, MOV_S5_0];
    let a = addresses(&code(&[&head, &load(12), &read(12)]));
    assert_eq!(a.unproven, Vec::<String>::new());
    // s[16:17] = scc ? s[12:13] : 0, s[18:19] = scc ? s[14:15] : 0.
    let select = [0x8590_800c, 0x8592_800e];
    let a = addresses(&code(&[&head, &load(12), &select, &read(16)]));
    assert_eq!(a.unproven, Vec::<String>::new());
    // NUM_RECORDS replaced by 1 or by another entry's, which no longer bounds the accesses to the buffer.
    for patch in [[0xbe8e_0381], [0xbe8e_0312]] {
        let a = addresses(&code(&[&head, &load(12), &smem(2, 16, 4, 0x20, NULL), &patch, &read(12)]));
        assert_eq!(a.unproven.len(), 1, "{:?}", a.unproven);
        assert!(a.unproven[0].contains("unknown origin"));
    }
    // s12 of the V# comes out of a buffer.
    let a = addresses(&code(&[&head, &load(12), &smem(8, 12, 12, 0, NULL), &read(12)]));
    assert_eq!(a.unproven.len(), 1);
    assert!(a.unproven[0].contains("unknown origin"));
}

#[test]
fn program_tables_are_bounded_by_the_code() {
    let getpc = 0xbe84_1f00; // s_getpc_b64 s[4:5]: byte 4
    assert_eq!(addresses(&code(&[&[getpc], &smem(0, 12, 4, 8, NULL)])).unproven, Vec::<String>::new());
    let a = addresses(&code(&[&[getpc], &smem(0, 12, 4, 0x100, NULL)]));
    assert_eq!(a.unproven, ["s_load_dword at 0x4: reads past the program"]);
    let a = addresses(&code(&[&[getpc], &smem(0, 12, 4, 0, 8)]));
    assert!(a.unproven[0].contains("constant table of the program at run time"));
    let a = addresses(&[0xdc30_8000, 0x007d_0002]);
    assert!(a.unproven[0].starts_with("global_load_dword at 0x0: takes its address from vector registers"), "{:?}", a.unproven);
}

#[test]
fn control_flow_the_walker_cannot_follow_is_refused_and_never_panics() {
    let flow = |code: &[u32]| {
        let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        Flow::of(&bytes, false, 2, &[]).map(|f| f.iter().map(|(i, _)| i.offset).collect::<Vec<_>>())
    };
    // s_cbranch_scc0 over the s_endpgm into s_code_end.
    let why = flow(&[0xbf84_0001, ENDPGM, 0xbf9f_0000]).unwrap_err();
    assert!(why.starts_with("s_code_end at 0x8: "), "{why}");
    let why = flow(&[0xbe80_2002]).unwrap_err();
    assert!(why.contains("s_setpc_b64 at 0x0: is no far jump"), "{why}");
    // s_getpc_b64 s[4:5]; s_add_u32 s4, s4, 16; s_addc_u32 s5, s5, 0; s_setpc_b64 s[4:5]; s_endpgm x2.
    let far = [0xbe84_1f00, 0x8004_ff04, 16, 0x8205_8005, 0xbe80_2004, ENDPGM, ENDPGM];
    assert_eq!(flow(&far), Ok(vec![0, 4, 12, 16, 20]));
    // The offset goes to another register than the jump reads.
    assert!(flow(&[0xbe84_1f00, 0x8006_ff06, 16, 0x8205_8005, 0xbe80_2004, ENDPGM]).is_err());
}

#[test]
#[ignore = "reads the shader corpus"]
fn heap_pointers_have_a_zero_high_half() {
    let catalog = ShaderCatalog::load(&discover_shader_catalog_path(), None).expect("shader corpus");
    let (mut seen, mut bad): (BTreeMap<String, usize>, Vec<String>) = Default::default();
    let (mut programs, mut launched, mut unproven, mut undeclared) = (0, 0, 0, 0);
    let mut why: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    for (&hash, range) in &catalog.by_hash {
        let container = Container::parse(&catalog.data[range.clone()]).unwrap();
        let program = native_programs(container.part(FourCC::DXIL).unwrap().data).unwrap().pop().unwrap();
        let StageIo::Cs(cs) = program.io else { continue };
        programs += 1;
        let NativeProgram { code, layout, wave64, .. } = &program;
        for (inst, s) in Flow::of(code, *wave64, cs.user_sgprs(), layout).unwrap().iter() {
            let Fields::Smem { data: Some(_), base: Operand::Scalar { code, dwords: 2 }, .. } = inst.fields(*wave64) else { continue };
            let (lo, hi) = (s.tag(code), s.tag(code + 1));
            let origin = match lo {
                Tag::User { dword, .. } => param_at(layout, dword).map_or("undeclared".to_owned(), |p| format!("{:?}", p.root)),
                Tag::Pc(_) => "Pc".to_owned(),
                other => format!("{other:?}"),
            };
            if matches!(lo, Tag::User { dword, .. } if is_heap_pointer(layout, dword)) && hi != Tag::Const(0) {
                bad.push(format!("{hash:016x} {:#x}", inst.offset));
            }
            *seen.entry(origin).or_default() += 1;
        }
        let Ok(launch) = launch_program(program) else { continue };
        launched += 1;
        let a = Addresses::of(&launch).unwrap();
        unproven += usize::from(!a.unproven.is_empty());
        undeclared += usize::from(a.user_reads.iter().any(|&d| param_at(&launch.layout, d).is_none()));
        for w in &a.unproven {
            let (name, reason) = w.split_once(" at ").unwrap();
            let reason = reason.split_once(": ").unwrap().1;
            why.entry(format!("{}: {reason}", name.split('_').take(2).collect::<Vec<_>>().join("_"))).or_default().insert(hash);
        }
    }
    println!("{programs} programs load through {seen:#?}");
    println!("{launched} launchable: {unproven} with an unproven address, {undeclared} reading undeclared user data");
    for (w, hashes) in &why {
        println!("  {w}: {} programs, e.g. {:016x}", hashes.len(), hashes.first().unwrap());
    }
    assert!(bad.is_empty(), "{} loads: {:?}", bad.len(), &bad[..bad.len().min(20)]);
}

#[test]
fn vector_accesses_name_the_descriptors_they_may_use() {
    let entry = |byte| Some(TableWord { pointer: 2, byte });
    let vector = |body: &[u32]| {
        let head = [&[0xbe84_0302, MOV_S5_0][..], &smem(2, 12, 4, 0, NULL), &smem(2, 16, 4, 0x20, NULL)].concat();
        let a = addresses(&[&head, body].concat());
        assert_eq!(a.unproven, Vec::<String>::new());
        let [v] = <[VectorAccess; 1]>::try_from(a.vector).unwrap();
        (v.from, v.strided, v.row)
    };
    // buffer_load_dwordx4 v[0:3], v0, s[12:15], 0 with idxen, offen or a 12-bit offset.
    let load = |bits: u32, rsrc: u32| [0xe038_0000 | bits, 0x8000_0000 | rsrc >> 2 << 16];
    let (idxen, offen) = (1 << 13, 1 << 12);
    assert_eq!(vector(&load(idxen, 12)), (entry(Some(0)), true, true));
    assert_eq!(vector(&load(idxen, 16)), (entry(Some(0x20)), true, true));
    assert_eq!(vector(&load(idxen | 4, 12)), (entry(Some(0)), true, false), "bytes 4..20 cross into the next row");
    assert_eq!(vector(&load(offen, 12)), (entry(Some(0)), false, false));
    assert_eq!(vector(&[load(idxen, 12)[0], load(idxen, 12)[1] & 0xff_ffff | 8 << 24]), (entry(Some(0)), true, false), "s8 is a run-time offset");
    assert_eq!(vector(&[0xe00c_2000, 0x8003_0000]), (entry(Some(0)), false, false), "a typed load converts");
    assert_eq!(vector(&[0xe078_2000, 0x8003_0000]), (entry(Some(0)), true, false), "a store");
    // s[12:15] = scc ? s[12:15] : s[16:19].
    let select = [0x858c_100c, 0x858e_120e];
    assert_eq!(vector(&[&select[..], &load(idxen, 12)].concat()), (entry(None), true, true));

    let access = |from| VectorAccess { what: String::new(), from, strided: true, row: true };
    let reaches = |from| [(2, 0x20), (2, 0x40), (3, 0x20)].map(|(p, b)| access(from).may_reach(p, b));
    assert_eq!(reaches(entry(Some(0x20))), [true, false, false]);
    assert_eq!(reaches(entry(None)), [true, true, false]);
    assert_eq!(reaches(None), [true; 3]);
}

/// The binder refuses a constant buffer that any other vector access may reach, and a view without a stride that `idxen` may reach.
#[test]
#[ignore = "reads the shader corpus"]
fn vector_reads_of_constant_buffers_stay_in_their_rows() {
    let catalog = ShaderCatalog::load(&discover_shader_catalog_path(), None).expect("shader corpus");
    let (mut launched, mut rows) = (0, 0);
    let (mut readers, mut loose, mut heap): (BTreeSet<u64>, BTreeSet<u64>, BTreeSet<u64>) = Default::default();
    for (&hash, range) in &catalog.by_hash {
        let Ok(launch) = super::super::program::native_launch(&catalog.data[range.clone()]) else { continue };
        launched += 1;
        let a = Addresses::of(&launch).unwrap();
        for u in launch.resources().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Cbv) {
            let pointer = launch.layout.iter().find(|p| p.root == u.root && p.slot == u.slot).unwrap().user_data;
            for v in a.vector.iter().filter(|v| v.may_reach(pointer, 4 * u.table_offset_dwords)) {
                rows += usize::from(v.row);
                if v.row { &mut readers } else { &mut loose }.insert(hash);
            }
        }
        let heaps: Vec<u8> = launch.layout.iter().filter(|p| p.root == RootType::ResourceHeap && p.sgprs > 0).map(|p| p.user_data).collect();
        if a.vector.iter().any(|v| v.strided && v.from.is_some_and(|w| heaps.contains(&w.pointer))) {
            heap.insert(hash);
        }
    }
    println!("{launched} launchable programs: {} index constant buffers by row with {rows} loads, {} index heap views by record", readers.len(), heap.len());
    assert!(!readers.is_empty() && loose.is_empty(), "accesses that may leave a row: {loose:x?}");
}
