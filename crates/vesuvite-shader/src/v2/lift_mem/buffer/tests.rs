use super::formats::{RAW_VIEW_STORES, raw_view_store_refusal};
use super::*;

#[test]
fn buffer_mnemonic_shapes() {
    let load4 = shape("buffer_load_dwordx4", false).unwrap();
    assert_eq!((load4.op, load4.count, load4.bits), (MemOp::Load, 4, 32));
    let f16 = shape("buffer_load_format_d16_xyz", false).unwrap();
    assert_eq!(
        (f16.count, f16.bits, f16.format, f16.d16),
        (3, 16, true, true)
    );
    let hi = shape("buffer_store_format_d16_hi_x", false).unwrap();
    assert!(hi.hi && hi.d16 && hi.op == MemOp::Store);
    assert_eq!(
        shape("buffer_atomic_cmpswap", true).unwrap().op,
        MemOp::Atomic {
            op: AtomicOp::CmpSwap,
            returns: true
        }
    );
    assert_eq!(shape("buffer_atomic_umax_x2", false).unwrap().bits, 64);
    assert_eq!(shape("tbuffer_load_format_xyzw", false).unwrap().count, 4);
    let us = shape("global_load_ushort", false).unwrap();
    assert_eq!((us.bits, us.signed), (16, false));
    let ub = shape("buffer_load_ubyte", false).unwrap();
    assert_eq!((ub.op, ub.count, ub.bits, ub.signed), (MemOp::Load, 1, 8, false));
    let sb = shape("buffer_load_sbyte", false).unwrap();
    assert_eq!((sb.op, sb.bits, sb.signed), (MemOp::Load, 8, true));
    let st = shape("buffer_store_byte", false).unwrap();
    assert_eq!((st.op, st.bits), (MemOp::Store, 8));
    assert_eq!(shape("global_load_sbyte", false).map(|s| (s.bits, s.signed)), Some((8, true)));
    assert_eq!(shape("global_store_byte", false).map(|s| s.bits), Some(8));
    let d16 = |n| shape(n, false).map(|s| (s.op, s.bits, s.d16, s.hi, s.signed));
    assert_eq!(d16("buffer_load_ubyte_d16"), Some((MemOp::Load, 8, true, false, false)));
    assert_eq!(d16("buffer_load_sbyte_d16_hi"), Some((MemOp::Load, 8, true, true, true)));
    assert_eq!(d16("buffer_store_byte_d16_hi"), Some((MemOp::Store, 8, true, true, false)));
    assert_eq!(d16("global_load_ubyte_d16_hi"), Some((MemOp::Load, 8, true, true, false)));
    assert!(shape("buffer_atomic_csub", false).is_none());
}

#[test]
fn unified_formats_list_channels_from_the_low_bit() {
    let f = |n| unified_format(n).map(|x| (x.widths, x.num, x.bytes()));
    assert_eq!(f(50), Some((&[10, 10, 10, 2][..], Num::Unorm, 4)));
    assert_eq!(f(24), Some((&[16, 16][..], Num::Snorm, 4)));
    assert_eq!(f(56), Some((&[8, 8, 8, 8][..], Num::Unorm, 4)));
    assert_eq!(f(36), Some((&[11, 11, 10][..], Num::Float, 4)));
    assert_eq!(f(13), Some((&[16][..], Num::Float, 2)));
    assert_eq!(f(19), Some((&[8, 8][..], Num::Sint, 2)));
    assert_eq!(f(77), Some((&[32, 32, 32, 32][..], Num::Float, 16)));
    assert_eq!(f(0), None);
    assert_eq!(f(78), None);
    let covered = (1..=77).filter(|&n| unified_format(n).is_some()).count();
    assert_eq!(covered, 77, "every Table 47 format has one entry");
}

const LITERAL: u32 = 255;

fn sop2(op: u32, dst: u32, a: u32, b: u32) -> u32 {
    0b10 << 30 | op << 23 | dst << 16 | b << 8 | a
}

fn s_mov(dst: u32, lit: u32) -> [u32; 2] {
    [0b1_0111_1101 << 23 | dst << 16 | 3 << 8 | LITERAL, lit]
}

/// A CS whose V# is root descriptor `s[2:3]` displaced by `k` through `lo_op`/`hi_op` (`s_add_u32`/`s_addc_u32` = 0/4),
/// then `tail`; the root is UAV slot 0.
fn program(lo_op: u32, hi_op: u32, hi_src: u32, k: u32, tail: &[u32]) -> crate::NativeProgram {
    use crate::{ComputeIo, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
    let mut words = vec![sop2(lo_op, 12, 2, LITERAL), k, sop2(hi_op, 13, hi_src, 128)];
    words.extend(s_mov(14, 1024));
    words.extend(s_mov(15, 3 << 28));
    words.extend(tail);
    words.push(0xbf81_0000);
    NativeProgram {
        stage: crate::HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![RootParam { root: RootType::Descriptor, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 2, slot: 0 }],
        used: vec![UsedResource {
            kind: ResourceType::Uav, root: RootType::Descriptor, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 2, slot: 0,
        }],
        io: StageIo::Cs(ComputeIo { rsrc2: 4 << 1, threads: [32, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn opts() -> super::super::super::contracts::V2Options {
    crate::v2::wave::build::options(crate::v2::wave::build::caps(super::super::super::ir::Width::W32, true))
}

/// `native` with a table at root 1, whose entry 0 is loaded to `s[16:19]` first: what a program writes, as nobody writes a root view.
fn with_table(mut native: crate::NativeProgram) -> crate::NativeProgram {
    use crate::{ResourceType, RootParam, RootType, StageIo, UsedResource};
    let front = [0xbe80_0000 | 5 << 16 | 3 << 8 | 128, 0x3d << 26 | 2 << 18 | 16 << 6 | 4 >> 1, 0x7d << 25, 0xbf8c_0000u32];
    native.code = front.iter().flat_map(|w| w.to_le_bytes()).chain(native.code).collect();
    native.layout.push(RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 });
    native.used.push(UsedResource {
        kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 8, user_data: 4, slot: 1,
    });
    let StageIo::Cs(io) = &mut native.io else { unreachable!() };
    io.rsrc2 = 5 << 1;
    native
}

/// The MUBUF words `w` through the table's view in `s[16:19]`.
fn in_table(w: [u32; 2]) -> [u32; 2] {
    [w[0], w[1] & !(0x1f << 16) | 4 << 16]
}

fn displaced(lo_op: u32, hi_op: u32, hi_src: u32, k: u32, tail: &[u32]) -> Result<(), V2Error> {
    crate::v2::driver::translate(&[], &program(lo_op, hi_op, hi_src, k, tail), opts(), 0).map(|_| ())
}

/// The sealed A/B/C module of `native`.
fn lifted(native: &crate::NativeProgram) -> super::super::super::ir::Module {
    use super::super::super::contracts::{LiftInput, LiftStage};
    let instructions = crate::gfx10::decode(&native.code).unwrap();
    let o = opts();
    let raw = LiftInput { container: &[], native, instructions: &instructions, options: &o };
    let s = super::super::super::lift_cfg::LiftCfg.lift(&raw, ()).unwrap();
    let s = super::super::super::lift_alu::LiftAlu.lift(&raw, s).unwrap();
    super::super::LiftMem.lift(&raw, s).unwrap().seal().unwrap()
}

/// `v_mov_b32 v1, 7; buffer_store_dword v1, v0, s[12:15], 0 offen`.
const STORE: [u32; 3] = [0x7e02_0287, 0x38 << 26 | 0x1c << 18 | 1 << 12, 1 << 8 | 3 << 16 | 128 << 24];

fn obligation(r: Result<(), V2Error>) -> &'static str {
    match r {
        Err(V2Error::Refused(r)) => r.obligation,
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_root_view_displaced_by_a_carried_constant_translates() {
    let m = lifted(&program(0, 4, 3, 0x40, &STORE));
    let op = |v: ValueId| &m.values[v.index()].op;
    let a = m.values.iter().find_map(|v| match &v.op { Op::Mem(a) if a.op == MemOp::Store => Some(a), _ => None }).unwrap();
    let Address::Offset { offset: Some(byte), .. } = a.address else { panic!("{:?}", a.address) };
    let Op::Int(IntOp::Add, args) = op(byte) else { panic!("{:?}", op(byte)) };
    assert!(args.as_slice().iter().any(|&x| *op(x) == Op::Bits(0x40)), "the displacement joins the byte offset");
    let wide_fit = m.values.iter().any(|v| matches!(&v.op, Op::Int(IntOp::Cmp { op: CmpOp::Le, .. }, c)
        if m.values[c.as_slice()[0].index()].ty == Ty::U64 && *op(c.as_slice()[1]) == Op::Bits(u64::from(u32::MAX))));
    assert!(wide_fit, "byte + soffset + k is bounded in 64 bits");
    let copy = [mubuf(0x0c, 0), in_table(mubuf(0x1c, 0))].concat();
    for k in [0x40, 0] {
        crate::v2::driver::translate(&[], &with_table(program(0, 4, 3, k, &copy)), opts(), 0).unwrap_or_else(|e| panic!("{k:#x}: {e:?}"));
        assert_eq!(obligation(displaced(0, 4, 3, k, &STORE)), "records: root view that is written");
    }
    assert_eq!(obligation(displaced(1, 5, 3, 0x10, &STORE)), super::super::provenance::NOT_FROM_ROOT, "a view below its root");
    assert_eq!(obligation(displaced(0, 4, 2, 0x40, &STORE)), super::super::provenance::UNTRACKED_HIGH);
    let s_buffer_load = [0x3d << 26 | 8 << 18 | 20 << 6 | 12 >> 1, 0x7d << 25];
    assert_eq!(obligation(displaced(0, 4, 3, 0x40, &s_buffer_load)), super::super::provenance::DISPLACED_ROOT);
}

/// MUBUF `op` with `vdata = v1`, `vaddr = v0`, `s[12:15]`, `soffset = 0`, `offen` and `offset`.
fn mubuf(op: u32, offset: u32) -> [u32; 2] {
    [0x38 << 26 | op << 18 | 1 << 12 | offset, 1 << 8 | 3 << 16 | 128 << 24]
}

/// `buffer_load_{u,s}byte v1, v0, s[12:15], 0 offen offset:3; buffer_store_byte v1, v0, s[12:15], 0 offen offset:5`.
fn byte_copy(load: u32) -> Vec<u32> {
    [mubuf(load, 3), mubuf(0x18, 5)].concat()
}

fn byte_accesses(m: &super::super::super::ir::Module) -> Vec<&MemAccess> {
    m.values.iter().filter_map(|v| match &v.op { Op::Mem(a) if a.flags.byte => Some(&**a), _ => None }).collect()
}

/// fuzz `oracle_indexed_strided_buffers` @0x5cc: `buffer_load_ubyte`/`sbyte`/`store_byte` lift as one guarded 1-byte
/// access each (Table 35 counts one byte), `sbyte` sign-extends bit 7, `ubyte` keeps the zero-extended byte.
#[test]
fn byte_buffer_accesses_lift_as_guarded_one_byte_accesses() {
    for (load, signed) in [(0x08, false), (0x09, true)] {
        let m = lifted(&program(0, 4, 3, 0, &byte_copy(load)));
        let byte = byte_accesses(&m);
        assert_eq!(byte.len(), 2, "one byte load and one byte store");
        assert_eq!((byte[0].op, byte[0].result), (MemOp::Load, Some(Ty::U32)));
        assert_eq!(byte[1].op, MemOp::Store);
        assert_eq!(m.values[byte[1].data.as_slice()[0].index()].ty, Ty::U32);
        assert!(byte.iter().all(|a| a.guard.is_some()), "both bounded by the V# range check");
        let one = m.values.iter().any(|v| v.ty == Ty::U64 && v.op == Op::Bits(1));
        assert!(one, "the OOB_SELECT=3 end is offset + soffset + 1");
        let sext = m.values.iter().any(|v| matches!(v.op, Op::Int(IntOp::SignExtend { from: 8 }, _)));
        assert_eq!(sext, signed, "load op {load:#x}");
    }
}

/// A sub-dword load through a root view returns its value; it once issued a result-less load and left `v1` unwritten.
#[test]
fn sub_dword_root_view_loads_return_their_value() {
    for (load, ty) in [(0x0a, Ty::U16), (0x0b, Ty::U16), (0x08, Ty::U32)] {
        let m = lifted(&program(0, 4, 3, 0, &[mubuf(load, 2), mubuf(0x1c, 8)].concat()));
        let a = m.values.iter().find_map(|v| match &v.op { Op::Mem(a) if a.op == MemOp::Load => Some(a), _ => None }).unwrap();
        assert_eq!(a.result, Some(ty), "load op {load:#x}");
    }
}

/// The byte kernels translate and pass spirv-val on wave32, wave64 lane pairs and native wave64.
#[test]
fn byte_buffer_accesses_translate_on_both_wave_widths() {
    use super::super::super::ir::Width;
    for load in [0x08, 0x09] {
        for (wave64, pin32) in [(false, true), (true, true), (true, false)] {
            let copy = [mubuf(load, 3), in_table(mubuf(0x18, 5))].concat();
            let mut native = with_table(program(0, 4, 3, 0, &copy));
            native.wave64 = wave64;
            let mut caps = crate::v2::wave::build::caps(if wave64 { Width::W64 } else { Width::W32 }, true);
            if !pin32 {
                caps.pin32_stages = 0;
            }
            crate::v2::driver::translate(&[], &native, crate::v2::wave::build::options(caps), 0)
                .unwrap_or_else(|e| panic!("load {load:#x} wave64={wave64} pin32={pin32}: {e:?}"));
        }
    }
}

/// fuzz `oracle_indexed_strided_buffers`' byte form: `idxen offen offset:3` through a stride-16 root view in every
/// `OOB_SELECT` mode translates and validates on wave32 and wave64 lane pairs.
#[test]
fn indexed_strided_byte_accesses_translate_in_every_oob_mode() {
    use super::super::super::ir::Width;
    let indexed = |op: u32| [0x38 << 26 | op << 18 | 1 << 13 | 1 << 12 | 3, 2 << 8 | 3 << 16 | 128 << 24];
    for mode in 0..4 {
        for load in [0x08, 0x09] {
            let mut tail = vec![sop2(0x10, 13, 13, LITERAL), 16 << 16];
            tail.extend(s_mov(15, mode << 28));
            tail.extend(indexed(0x18));
            tail.extend(indexed(load));
            let shipped = [&tail[..tail.len() - 4], &indexed(load), &in_table(indexed(0x18))].concat();
            let m = lifted(&program(0, 4, 3, 0, &tail));
            let byte = byte_accesses(&m);
            assert_eq!(byte.len(), 2, "mode {mode}");
            assert!(byte.iter().all(|a| a.guard.is_some()), "mode {mode}: Table 35 bound");
            for wave64 in [false, true] {
                let mut native = with_table(program(0, 4, 3, 0, &shipped));
                native.wave64 = wave64;
                let caps = crate::v2::wave::build::caps(if wave64 { Width::W64 } else { Width::W32 }, true);
                crate::v2::driver::translate(&[], &native, crate::v2::wave::build::options(caps), 0)
                    .unwrap_or_else(|e| panic!("mode {mode} load {load:#x} wave64={wave64}: {e:?}"));
            }
        }
    }
}

/// fuzz `oracle_mtbuf_stores_are_refused`: a formatted store through a raw view refuses fail-closed, naming its mnemonic.
#[test]
fn formatted_stores_through_a_raw_view_refuse_naming_the_instruction() {
    for (count, name) in [(1, "tbuffer_store_format_x"), (2, "tbuffer_store_format_xy"), (4, "tbuffer_store_format_xyzw")] {
        let store: [u32; 2] = [0x3a << 26 | 20 << 19 | (count + 3) << 16 | 1 << 13, 128 << 24 | (12 / 4) << 16 | 1 << 8];
        let code: Vec<u8> = store.iter().chain(&[0xbf81_0000]).flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(crate::gfx10::decode(&code).unwrap()[0].name(), Some(name));
        assert_eq!(obligation(displaced(0, 4, 3, 0, &store)), format!("{name} through a raw buffer view"));
    }
    for (n, why) in RAW_VIEW_STORES {
        assert_eq!(raw_view_store_refusal(n), *why);
        assert!(why.starts_with(n) && n.contains("store_format"), "{why}");
    }
}

#[test]
fn constant_stride_element_offset_folds_u64_overflow_check() {
    let indexed_load = [0x38 << 26 | 0x0c << 18 | 1 << 13, 2 << 8 | 3 << 16 | 128 << 24];
    for (stride, expect_shl, expect_mul, expect_limit) in [
        (0u32, false, false, None),
        (1, false, false, None),
        (16, true, false, Some(u32::MAX / 16)),
        (12, false, true, Some(u32::MAX / 12)),
    ] {
        let mut tail = vec![sop2(0x10, 13, 13, LITERAL), stride << 16];
        tail.extend(s_mov(15, 3 << 28));
        tail.extend(indexed_load);
        let native = program(0, 4, 3, 0, &tail);
        let m = lifted(&native);
        let has_u64_mul = m.values.iter().any(|v| v.ty == Ty::U64 && matches!(v.op, Op::Int(IntOp::Mul, _)));
        assert!(!has_u64_mul, "stride={stride}: no U64 multiply for constant stride");
        let has_shl = m.values.iter().any(|v| {
            v.ty == Ty::U32
                && matches!(&v.op, Op::Int(IntOp::Shl, a) if m.values[a.as_slice()[1].index()].op == Op::Bits(u64::from(stride.trailing_zeros())))
        });
        assert_eq!(has_shl, expect_shl, "stride={stride}: power-of-two shift");
        let has_u32_mul = m.values.iter().any(|v| {
            v.ty == Ty::U32
                && matches!(&v.op, Op::Int(IntOp::Mul, a) if m.values[a.as_slice()[1].index()].op == Op::Bits(u64::from(stride)))
        });
        assert_eq!(has_u32_mul, expect_mul, "stride={stride}: non-pow2 u32 multiply");
        if let Some(limit) = expect_limit {
            let has_bound = m.values.iter().any(|v| {
                matches!(&v.op, Op::Int(IntOp::Cmp { op: CmpOp::Le, signed: false }, a)
                    if m.values[a.as_slice()[0].index()].ty == Ty::U32
                        && m.values[a.as_slice()[1].index()].op == Op::Bits(u64::from(limit)))
            });
            assert!(has_bound, "stride={stride}: 32-bit ULessThanEqual against u32::MAX / {stride}");
        }
        crate::v2::driver::translate(&[], &native, opts(), 0).unwrap();
    }
}

#[test]
fn constant_stride_element_offset_boundary_values_match_u64_oracle() {
    let eval_ir = |m: &super::super::super::ir::Module, root: ValueId, v0: u32, v1: u32| -> u64 {
        let mut cache = vec![None; m.values.len()];
        fn go(m: &super::super::super::ir::Module, id: ValueId, v0: u32, v1: u32, cache: &mut [Option<u64>]) -> u64 {
            if let Some(v) = cache[id.index()] {
                return v;
            }
            let out = match &m.values[id.index()].op {
                Op::Bits(b) => *b,
                Op::Sys(super::super::super::ir::SysValue::LocalId(0)) => u64::from(v0),
                Op::Sys(super::super::super::ir::SysValue::LocalId(1)) => u64::from(v1),
                Op::Bitcast(s) => go(m, *s, v0, v1, cache),
                Op::Extract { value, index } => {
                    let base = go(m, *value, v0, v1, cache);
                    if *index == 0 { base & 0xffff_ffff } else { base >> 32 }
                }
                Op::Compose(ps) => {
                    let lo = go(m, ps[0], v0, v1, cache) & 0xffff_ffff;
                    let hi = go(m, ps[1], v0, v1, cache) & 0xffff_ffff;
                    lo | (hi << 32)
                }
                Op::Select { condition, yes, no } => {
                    if go(m, *condition, v0, v1, cache) != 0 {
                        go(m, *yes, v0, v1, cache)
                    } else {
                        go(m, *no, v0, v1, cache)
                    }
                }
                Op::Int(iop, a) => {
                    let x = go(m, a.as_slice()[0], v0, v1, cache) as u32;
                    let y = go(m, a.as_slice()[1], v0, v1, cache) as u32;
                    match iop {
                        IntOp::Add => u64::from(x.wrapping_add(y)),
                        IntOp::Mul => u64::from(x.wrapping_mul(y)),
                        IntOp::Shl => u64::from(x.wrapping_shl(y & 31)),
                        IntOp::Cmp { op: CmpOp::Le, signed: false } => u64::from(x <= y),
                        IntOp::Cmp { op: CmpOp::Ge, signed: false } => u64::from(x >= y),
                        other => panic!("unexpected int op {other:?}"),
                    }
                }
                other => panic!("unexpected op {other:?}"),
            };
            cache[id.index()] = Some(out);
            out
        }
        go(m, root, v0, v1, &mut cache)
    };
    let indexed_offen = [0x38 << 26 | 0x0c << 18 | 1 << 13 | 1 << 12, 2 << 8 | 3 << 16 | 128 << 24];
    for stride in [0u32, 1, 2, 4, 12, 16, 24, 64, 16383] {
        let mut tail = vec![sop2(0x10, 13, 13, LITERAL), stride << 16];
        tail.extend(s_mov(15, 2 << 28));
        tail.extend(indexed_offen);
        let mut native = program(0, 4, 3, 0, &tail);
        native.io = crate::StageIo::Cs(crate::ComputeIo { rsrc2: (4 << 1) | (1 << 11), threads: [32, 2, 1] });
        let m = lifted(&native);
        let mem = m.values.iter().find_map(|v| match &v.op { Op::Mem(a) => Some(&**a), _ => None }).unwrap();
        let Address::Offset { offset: Some(byte), .. } = mem.address else { panic!() };
        let Op::Select { yes: fits, .. } = m.values[mem.guard.unwrap().index()].op else { panic!() };
        let mut indices = vec![0u32, 1, u32::MAX - 1, u32::MAX];
        if stride >= 2 {
            let lim = u32::MAX / stride;
            indices.extend([lim - 1, lim, lim + 1]);
        }
        let offsets = [0u32, 1, 3, 15, 16, u32::MAX - 1, u32::MAX];
        for &idx in &indices {
            for &off in &offsets {
                let exact = u64::from(idx) * u64::from(stride) + u64::from(off);
                let want_fits = exact <= u64::from(u32::MAX);
                let got_fits = eval_ir(&m, fits, idx, off) != 0;
                assert_eq!(got_fits, want_fits, "stride={stride} idx={idx} off={off}");
                if want_fits {
                    let got_byte = eval_ir(&m, byte, idx, off) as u32;
                    assert_eq!(got_byte, exact as u32, "stride={stride} idx={idx} off={off}");
                }
            }
        }
    }
    let indexed_only = [0x38 << 26 | 0x0c << 18 | 1 << 13, 2 << 8 | 3 << 16 | 128 << 24];
    for stride in [4u32, 12, 16, 24, 64] {
        use crate::{ComputeIo, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
        let words = [0xbe85_0380u32, 0xf408_0302, 0xfa00_0000, indexed_only[0], indexed_only[1], 0xbf81_0000];
        let native = NativeProgram {
            stage: crate::HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 0 }],
            used: vec![UsedResource {
                kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride, dwords: 4, user_data: 4, slot: 0,
            }],
            io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [32, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let m = lifted(&native);
        assert!(!m.values.iter().any(|v| v.ty == Ty::U64 && matches!(v.op, Op::Int(IntOp::Mul, _))));
        let mem = m.values.iter().find_map(|v| match &v.op { Op::Mem(a) => Some(&**a), _ => None }).unwrap();
        let Address::Offset { offset: Some(byte), .. } = mem.address else { panic!() };
        let fits = mem.guard.unwrap();
        let lim = u32::MAX / stride;
        for idx in [0u32, 1, lim - 1, lim, lim + 1, u32::MAX] {
            let exact = u64::from(idx) * u64::from(stride);
            let want_fits = exact <= u64::from(u32::MAX);
            assert_eq!(eval_ir(&m, fits, idx, 0) != 0, want_fits, "table stride={stride} idx={idx}");
            if want_fits {
                assert_eq!(eval_ir(&m, byte, idx, 0) as u32, exact as u32, "table stride={stride} idx={idx}");
            }
        }
    }
}
