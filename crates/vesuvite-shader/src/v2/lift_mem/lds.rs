//! C: LDS accesses and the DS cross-lane ops.
use super::super::contracts::{Phase, V2Error};
use super::super::ir::{Address, Args, AtomicOp, IntOp, LaneOp, MaskOp, MemOp, MemSpace, Op, Scalar, Ty};
use super::super::lift_cfg::SiteCx;
use super::buffer::int;
use super::{Facts, access, fill_result, role, vec_ty};
use crate::gfx10::Fields;

/// What a DS mnemonic does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Ds {
    pub op: MemOp,
    /// Element width: 16, 32 or 64.
    pub bits: u8,
    /// Elements per address (b96/b128 widen one access).
    pub count: u8,
    /// `read2`/`write2`: two addresses; `scale` bytes per offset unit.
    pub pair: bool,
    pub scale: u16,
    pub hi: bool,
    pub d16: bool,
    /// A 16-bit load sign-extends into the whole register.
    pub signed: bool,
}

fn ds_atomic(base: &str) -> Option<AtomicOp> {
    Some(match base {
        "add" => AtomicOp::Add,
        "sub" => AtomicOp::Sub,
        "inc" => AtomicOp::Inc,
        "dec" => AtomicOp::Dec,
        "min_i32" | "min_i64" => AtomicOp::SMin,
        "max_i32" | "max_i64" => AtomicOp::SMax,
        "min_u32" | "min_u64" => AtomicOp::UMin,
        "max_u32" | "max_u64" => AtomicOp::UMax,
        "and" => AtomicOp::And,
        "or" => AtomicOp::Or,
        "xor" => AtomicOp::Xor,
        "wrxchg" => AtomicOp::Swap,
        "cmpst" => AtomicOp::CmpSwap,
        "cmpst_f32" => AtomicOp::FCmpSwap,
        "min_f32" => AtomicOp::FMin,
        "max_f32" => AtomicOp::FMax,
        "add_f32" => AtomicOp::FAdd,
        _ => return None,
    })
}

pub(super) fn ds(name: &str) -> Option<Ds> {
    let body = name.strip_prefix("ds_")?;
    let mut d = Ds {
        op: MemOp::Load,
        bits: 32,
        count: 1,
        pair: false,
        scale: 4,
        hi: body.ends_with("_d16_hi"),
        d16: body.contains("_d16"),
        signed: false,
    };
    let width = |t: &str| -> Option<(u8, u8)> {
        Some(match t {
            "b32" | "u32" | "i32" | "f32" => (32, 1),
            "b64" | "u64" | "i64" | "f64" => (64, 1),
            "b96" => (32, 3),
            "b128" => (32, 4),
            "u16" | "b16" | "i16" => (16, 1),
            _ => return None,
        })
    };
    let head = body.split("_d16").next()?;
    if let Some(rest) = head
        .strip_prefix("read")
        .or_else(|| head.strip_prefix("write"))
    {
        d.op = if head.starts_with("read") {
            MemOp::Load
        } else {
            MemOp::Store
        };
        let (kind, ty) = rest.split_once('_')?;
        match kind {
            "" => {}
            "2" => d.pair = true,
            "2st64" => {
                d.pair = true;
                d.scale = 256;
            }
            _ => return None,
        }
        (d.bits, d.count) = width(ty)?;
        d.signed = ty == "i16" && !d.d16;
        if d.pair {
            d.scale *= u16::from(d.bits / 32).max(1);
        }
        return Some(d);
    }
    let (op, ty) = head.rsplit_once('_')?;
    let (bits, _) = width(ty)?;
    let base = op.strip_suffix("_rtn").unwrap_or(op);
    let typed = format!("{base}_{ty}");
    // A float type names its own operation; only integer types share the untyped one.
    let atomic = match ds_atomic(&typed) {
        Some(op) => op,
        None if ty.starts_with('f') => return None,
        None => ds_atomic(base)?,
    };
    d.bits = bits;
    d.op = MemOp::Atomic {
        op: atomic,
        returns: op.ends_with("_rtn"),
    };
    Some(d)
}

/// DS: LDS loads, stores and atomics; `ds_swizzle`/`ds_bpermute`/`ds_permute` are pure lane ops.
pub(super) fn lift(cx: &mut SiteCx<'_>, f: &Facts) -> Result<(), V2Error> {
    let name = f.name();
    let &Fields::Ds {
        offset0,
        offset1,
        gds,
        ..
    } = &f.fields
    else {
        return Err(cx.refuse(Phase::Lift, "ds fields expected"));
    };
    if gds {
        return Err(cx.refuse(Phase::Lift, "global data share access"));
    }
    match name {
        "ds_swizzle_b32" => {
            let pattern = u16::from(offset1) << 8 | u16::from(offset0);
            if pattern >= 0xc000 {
                return Err(cx.refuse(Phase::Lift, "ds_swizzle_b32 rotate or FFT mode"));
            }
            let src = cx.read(role::addr(0), Ty::U32)?;
            // Lane ops fetch inactive lanes; an inactive swizzle source reads 0 under the live EXEC.
            let exec = cx.exec().0;
            let active = cx.push(Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[exec])));
            let zero = cx.konst(Ty::U32, 0);
            let src = cx.push(Ty::U32, Op::Select { condition: active, yes: src, no: zero });
            return fill_result(
                cx,
                f,
                Ty::U32,
                Op::Lane(LaneOp::Swizzle(pattern), Args::new(&[src])),
            );
        }
        "ds_bpermute_b32" | "ds_permute_b32" => {
            let address = cx.read(role::addr(0), Ty::U32)?;
            let offset = u16::from(offset1) << 8 | u16::from(offset0);
            let address = if offset == 0 {
                address
            } else {
                let o = cx.konst(Ty::U32, u64::from(offset));
                int(cx, Ty::U32, IntOp::Add, &[address, o])
            };
            let value = cx.read(role::DATA, Ty::U32)?;
            let (op, value) = if name == "ds_bpermute_b32" {
                // Lane ops fetch inactive lanes; an inactive bpermute source reads 0 under the live EXEC.
                let exec = cx.exec().0;
                let active = cx.push(Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[exec])));
                let zero = cx.konst(Ty::U32, 0);
                (LaneOp::Bpermute, cx.push(Ty::U32, Op::Select { condition: active, yes: value, no: zero }))
            } else {
                (LaneOp::Permute, value)
            };
            return fill_result(cx, f, Ty::U32, Op::Lane(op, Args::new(&[address, value])));
        }
        _ => {}
    }
    let d = ds(name).ok_or_else(|| cx.refuse(Phase::Lift, "unsupported LDS operation"))?;
    let address = cx.read(role::addr(0), Ty::U32)?;
    let offsets = if d.pair {
        [u16::from(offset0) * d.scale, u16::from(offset1) * d.scale]
    } else {
        [u16::from(offset1) << 8 | u16::from(offset0), 0]
    };
    let element = match d.bits {
        16 => Scalar::U16,
        64 => Scalar::U64,
        _ => Scalar::U32,
    };
    let per = d.count * if d.pair { 2 } else { 1 };
    let float = matches!(
        d.op,
        MemOp::Atomic {
            op: AtomicOp::FMin | AtomicOp::FMax | AtomicOp::FAdd,
            ..
        }
    );
    // `FCmpSwap` stays on untyped words: `emit_atomic` compares as f32, and the serial CAS trace binds only uncast operands.
    let elem_ty = if float { Ty::F32 } else { Ty::S(element) };
    let mut data = Vec::new();
    match d.op {
        MemOp::Load => {}
        MemOp::Store if d.bits == 16 => {
            let word = cx.read(role::DATA, Ty::U32)?;
            data.push(cx.push(
                Ty::U16,
                Op::Extract {
                    value: word,
                    index: u8::from(d.hi),
                },
            ));
        }
        MemOp::Store if d.pair => {
            let a = cx.read(role::DATA, vec_ty(element, d.count))?;
            let b = cx.read(role::DATA1, vec_ty(element, d.count))?;
            data.push(cx.push(vec_ty(element, 2 * d.count), Op::Compose(vec![a, b])));
        }
        MemOp::Store => data.push(cx.read(role::DATA, vec_ty(element, d.count))?),
        MemOp::Atomic {
            op: AtomicOp::CmpSwap | AtomicOp::FCmpSwap,
            ..
        } => {
            let cmp = cx.read(role::DATA, elem_ty)?;
            let src = cx.read(role::DATA1, elem_ty)?;
            data.extend([src, cmp]);
        }
        MemOp::Atomic { .. } => data.push(cx.read(role::DATA, elem_ty)?),
        _ => return Err(cx.refuse(Phase::Lift, "unsupported LDS operation")),
    }
    let result = match d.op {
        MemOp::Load if d.bits == 16 => Some(Ty::U16),
        MemOp::Load => Some(vec_ty(element, per)),
        MemOp::Atomic { returns: true, .. } => Some(elem_ty),
        _ => None,
    };
    let after = f
        .after
        .ok_or_else(|| cx.refuse(Phase::Lift, "LDS access without an effect slot"))?;
    let mut a = access(after, d.op, MemSpace::Lds, cx.exec());
    a.address = Address::Lds { address, offsets };
    a.data = Args::new(&data);
    a.result = result;
    a.flags.d16 = d.d16;
    let eff = cx.fill_effect(Op::Mem(Box::new(a)))?;
    for _ in 1..f.effects {
        cx.elide_effect()?;
    }
    let Some(ty) = result.filter(|_| !f.defs.is_empty()) else {
        return Ok(());
    };
    if d.bits != 16 {
        return fill_result(cx, f, ty, Op::Loaded(eff));
    }
    let half = cx.push(Ty::U16, Op::Loaded(eff));
    let zero = cx.konst(Ty::U16, 0);
    let pair = cx.push(Ty::U16X2, Op::Compose(vec![half, zero]));
    let word = cx.push(Ty::U32, Op::Bitcast(pair));
    if d.signed {
        return fill_result(cx, f, Ty::U32, Op::Int(IntOp::SignExtend { from: 16 }, Args::new(&[word])));
    }
    if !d.d16 {
        return fill_result(cx, f, Ty::U32, Op::Bitcast(word));
    }
    let old = cx.read(role::OLD, Ty::U32)?;
    let (keep, shift) = if d.hi { (0xffff, 16) } else { (0xffff_0000, 0) };
    let keep = cx.konst(Ty::U32, keep);
    let kept = int(cx, Ty::U32, IntOp::And, &[old, keep]);
    let amount = cx.konst(Ty::U32, shift);
    let placed = int(cx, Ty::U32, IntOp::Shl, &[word, amount]);
    fill_result(
        cx,
        f,
        Ty::U32,
        Op::Int(IntOp::Or, Args::new(&[kept, placed])),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Oracle `fuzz_cross_lane_rows`: EXEC set mid-block, then `ds_bpermute`; an inactive source reads 0, so the data is gated by the live EXEC, not the block's.
    #[test]
    fn bpermute_data_is_gated_by_the_live_exec() {
        use super::super::super::driver::{Checkpoint, Observer, run};
        use super::super::super::ir::{Module, ValueId};
        use super::super::super::wave::build::{caps, options};
        /// The lifted bpermute data's gate: `(no arm, LaneBit mask)` ops, or why it has none.
        struct Tap(Option<Result<(Op, Op), String>>);
        impl Observer for Tap {
            fn module(&mut self, at: Checkpoint, m: &Module) {
                if at != Checkpoint::Lift {
                    return;
                }
                let op = |x: ValueId| m.values[x.index()].op.clone();
                let src = m.values.iter().find_map(|v| match &v.op {
                    Op::Lane(LaneOp::Bpermute, a) => Some(a.as_slice()[1]),
                    _ => None,
                });
                self.0 = Some(match src.map(op) {
                    Some(Op::Select { condition, no, .. }) => match op(condition) {
                        Op::Mask(MaskOp::LaneBit, mask) => Ok((op(no), op(mask.as_slice()[0]))),
                        other => Err(format!("gate {other:?}")),
                    },
                    other => Err(format!("bpermute data must be EXEC-gated, got {other:?}")),
                });
            }
        }
        let code: [u32; 12] = [
            0xBEFE_03FF, 0x00FF_FF00, // s_mov_b32 exec_lo, 0x00ffff00
            0xBEFF_03FF, 0x0F0F_F0F0, // s_mov_b32 exec_hi, 0x0f0ff0f0
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xDACC_0000, 0x0200_0001, // ds_bpermute_b32 v2, v1, v0
            0xBF8C_0000, // s_waitcnt 0
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xD834_0000, 0x0000_0201, // ds_write_b32 v1, v2
            0xBF81_0000,
        ];
        let native = crate::NativeProgram {
            stage: crate::HwStage::Cs,
            wave64: true,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: crate::StageIo::Cs(crate::ComputeIo { rsrc2: 0, threads: [64, 1, 1] }),
            code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let mut tap = Tap(None);
        let r = run(b"", &native, options(caps(super::super::super::ir::Width::W32, true)), &mut tap);
        let (no, mask) = tap.0.unwrap_or_else(|| panic!("lift: {:?}", r.err())).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(no, Op::Bits(0), "an inactive source reads 0");
        assert_ne!(mask, Op::EntryExec, "the live EXEC, not the entry EXEC");
    }

    #[test]
    fn swizzle_after_exec_restore_ignores_stale_block_exec() {
        use super::super::super::driver::{Checkpoint, Observer, run};
        use super::super::super::host::HostModule;
        use super::super::super::ir::{FetchGate, HostOp, Module};
        use super::super::super::wave::build::{caps, options};

        struct Tap {
            lifted: Option<(Op, Op, Op, bool)>,
            sealed: Option<(FetchGate, bool)>,
        }
        impl Observer for Tap {
            fn module(&mut self, at: Checkpoint, m: &Module) {
                if at != Checkpoint::Lift {
                    return;
                }
                let (blk_exec, src) = m.blocks.iter().find_map(|blk| {
                    blk.instructions.iter().find_map(|&v| match &m.values[v.index()].op {
                        Op::Lane(LaneOp::Swizzle(0x041f), a) => Some((blk.exec.0, a.as_slice()[0])),
                        _ => None,
                    })
                }).expect("lifted swizzle");
                let Op::Select { condition, no, .. } = m.values[src.index()].op else {
                    panic!("expected Select gate, got {:?}", m.values[src.index()].op);
                };
                let Op::Mask(MaskOp::LaneBit, mask) = &m.values[condition.index()].op else {
                    panic!("expected LaneBit condition, got {:?}", m.values[condition.index()].op);
                };
                let mut root = mask.as_slice()[0];
                let same_as_blk = root == blk_exec;
                for _ in 0..8 {
                    match &m.values[root.index()].op {
                        Op::Bitcast(inner) => root = *inner,
                        Op::Mask(MaskOp::FromBits | MaskOp::ToBits, a) => root = a.as_slice()[0],
                        _ => break,
                    }
                }
                self.lifted = Some((
                    m.values[blk_exec.index()].op.clone(),
                    m.values[no.index()].op.clone(),
                    m.values[root.index()].op.clone(),
                    same_as_blk,
                ));
            }
            fn lowered(&mut self, host: &HostModule) {
                host.verify().unwrap();
                let (gate, src) = host.module.values.iter().find_map(|v| match &v.op {
                    Op::Host(HostOp::LaneFetch { op: LaneOp::Swizzle(0x041f), args, gate }) => {
                        Some((*gate, args.as_slice()[0]))
                    }
                    _ => None,
                }).expect("sealed swizzle LaneFetch");
                let has_zero_select = matches!(
                    host.module.values[src.index()].op,
                    Op::Select { no, .. } if host.module.values[no.index()].op == Op::Bits(0)
                );
                self.sealed = Some((gate, has_zero_select));
            }
        }
        // Save EXEC, narrow via v_cmpx + s_cbranch_execz, restore EXEC in merge block, then ds_swizzle_b32.
        let code: [u32; 13] = [
            0xBE90_047E, // s_mov_b64 s[16:17], exec
            0x7DA8_0090, // v_cmpx_gt_u32_e32 16, v0
            0xBF88_0002, // s_cbranch_execz +2
            0x3400_0081, // v_lshlrev_b32 v0, 1, v0
            0xBF80_0000, // s_nop 0
            0xBEFE_0410, // s_mov_b64 exec, s[16:17]
            0xD8D4_041F, 0x0200_0000, // ds_swizzle_b32 v2, v0 offset:0x041f
            0xBF8C_0000, // s_waitcnt 0
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xD834_0000, 0x0000_0201, // ds_write_b32 v1, v2
            0xBF81_0000, // s_endpgm
        ];
        let native = crate::NativeProgram {
            stage: crate::HwStage::Cs,
            wave64: true,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: crate::StageIo::Cs(crate::ComputeIo { rsrc2: 1 << 15, threads: [64, 1, 1] }),
            code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let mut tap = Tap { lifted: None, sealed: None };
        run(b"", &native, options(caps(super::super::super::ir::Width::W64, true)), &mut tap).unwrap();
        let (blk_exec, no, live_mask, same_as_blk) = tap.lifted.expect("lifted snapshot");
        assert!(!same_as_blk, "swizzle gate must not use stale blk.exec");
        assert_ne!(blk_exec, Op::EntryExec, "merge block entry blk.exec must be narrowed");
        assert_eq!(no, Op::Bits(0), "inactive swizzle source reads 0");
        assert_eq!(live_mask, Op::EntryExec, "swizzle must gate on restored live EXEC, not stale blk.exec");
        let (gate, has_zero_select) = tap.sealed.expect("sealed snapshot");
        assert_eq!(gate, FetchGate::RUN, "swizzle LaneFetch must not attach stale blk.exec");
        assert!(!has_zero_select, "restored EntryExec on whole-wave CS must not mask lanes to 0");
    }

    #[test]
    fn swizzle_under_narrowed_live_exec_zeroes_inactive_lanes() {
        use super::super::super::driver::{Checkpoint, Observer, run};
        use super::super::super::host::HostModule;
        use super::super::super::ir::{FetchGate, HostOp, Module};
        use super::super::super::wave::build::{caps, options};

        struct Tap {
            lifted: Option<(Op, Op, Op, bool)>,
            sealed: Option<(FetchGate, bool)>,
        }
        impl Observer for Tap {
            fn module(&mut self, at: Checkpoint, m: &Module) {
                if at != Checkpoint::Lift {
                    return;
                }
                let (blk_exec, src) = m.blocks.iter().find_map(|blk| {
                    blk.instructions.iter().find_map(|&v| match &m.values[v.index()].op {
                        Op::Lane(LaneOp::Swizzle(0x041f), a) => Some((blk.exec.0, a.as_slice()[0])),
                        _ => None,
                    })
                }).expect("lifted swizzle");
                let Op::Select { condition, no, .. } = m.values[src.index()].op else {
                    panic!("expected Select gate, got {:?}", m.values[src.index()].op);
                };
                let Op::Mask(MaskOp::LaneBit, mask) = &m.values[condition.index()].op else {
                    panic!("expected LaneBit condition, got {:?}", m.values[condition.index()].op);
                };
                let mut root = mask.as_slice()[0];
                let same_as_blk = root == blk_exec;
                for _ in 0..8 {
                    match &m.values[root.index()].op {
                        Op::Bitcast(inner) => root = *inner,
                        Op::Mask(MaskOp::FromBits | MaskOp::ToBits, a) => root = a.as_slice()[0],
                        _ => break,
                    }
                }
                self.lifted = Some((
                    m.values[blk_exec.index()].op.clone(),
                    m.values[no.index()].op.clone(),
                    m.values[root.index()].op.clone(),
                    same_as_blk,
                ));
            }
            fn lowered(&mut self, host: &HostModule) {
                host.verify().unwrap();
                let (gate, src) = host.module.values.iter().find_map(|v| match &v.op {
                    Op::Host(HostOp::LaneFetch { op: LaneOp::Swizzle(0x041f), args, gate }) => {
                        Some((*gate, args.as_slice()[0]))
                    }
                    _ => None,
                }).expect("sealed swizzle LaneFetch");
                let gated_zero = matches!(
                    host.module.values[src.index()].op,
                    Op::Select { no, .. } if host.module.values[no.index()].op == Op::Bits(0)
                );
                self.sealed = Some((gate, gated_zero));
            }
        }
        let code: [u32; 12] = [
            0xBEFE_03FF, 0x00FF_FF00, // s_mov_b32 exec_lo, 0x00ffff00
            0xBEFF_03FF, 0x0F0F_F0F0, // s_mov_b32 exec_hi, 0x0f0ff0f0
            0xD8D4_041F, 0x0200_0000, // ds_swizzle_b32 v2, v0 offset:0x041f
            0xBF8C_0000, // s_waitcnt 0
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xD834_0000, 0x0000_0201, // ds_write_b32 v1, v2
            0xBF81_0000, // s_endpgm
        ];
        let native = crate::NativeProgram {
            stage: crate::HwStage::Cs,
            wave64: true,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: crate::StageIo::Cs(crate::ComputeIo { rsrc2: 1 << 15, threads: [64, 1, 1] }),
            code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let mut tap = Tap { lifted: None, sealed: None };
        run(b"", &native, options(caps(super::super::super::ir::Width::W64, true)), &mut tap).unwrap();
        let (blk_exec, no, live_mask, same_as_blk) = tap.lifted.expect("lifted snapshot");
        assert!(!same_as_blk, "swizzle gate must not use wider blk.exec");
        assert_eq!(blk_exec, Op::EntryExec, "block entry EXEC is wider than mid-block narrowed EXEC");
        assert_eq!(no, Op::Bits(0), "inactive swizzle source reads 0");
        assert_ne!(live_mask, Op::EntryExec, "swizzle must gate on narrowed live EXEC, not wider blk.exec");
        let (gate, gated_zero) = tap.sealed.expect("sealed snapshot");
        assert_eq!(gate, FetchGate::RUN, "swizzle LaneFetch has no FetchGate.exec");
        assert!(gated_zero, "narrowed live EXEC zeroing Select must survive into HostModule");
    }

    #[test]
    fn swizzle_partial_wave_and_ps_launch_gates_and_zero_source() {
        use super::super::super::certify::CertifiedRoute;
        use super::super::super::contracts::{SpirvEmitter, WavePlan};
        use super::super::super::driver::{Checkpoint, Observer, run};
        use super::super::super::emit_spirv::Emitter;
        use super::super::super::host::HostModule;
        use super::super::super::ir::{FetchGate, HostOp, Module, SysValue, ValueId, Width};
        use super::super::super::opt::Optimize;
        use super::super::super::wave::build::{Build, args, caps, export, options};
        use super::super::super::wave::dependence::zero_where_unlaunched;

        // 1) Partial compute wave ([70,1,1], r=6) with xor-2 swizzle (lane 4 reads unlaunched lane 6).
        struct Tap {
            opt_preserved: bool,
            sealed_gate: Option<FetchGate>,
        }
        impl Observer for Tap {
            fn module(&mut self, at: Checkpoint, m: &Module) {
                if at != Checkpoint::Opt {
                    return;
                }
                let src = m.values.iter().find_map(|v| match &v.op {
                    Op::Lane(LaneOp::Swizzle(0x081f), a) => Some(a.as_slice()[0]),
                    _ => None,
                }).expect("swizzle after opt");
                self.opt_preserved = zero_where_unlaunched(m, src);
            }
            fn lowered(&mut self, host: &HostModule) {
                host.verify().unwrap();
                self.sealed_gate = host.module.values.iter().find_map(|v| match &v.op {
                    Op::Host(HostOp::LaneFetch { op: LaneOp::Swizzle(0x081f), gate, .. }) => Some(*gate),
                    _ => None,
                });
            }
        }
        let code: [u32; 7] = [
            0xD8D4_081F, 0x0200_0000, // ds_swizzle_b32 v2, v0 offset:0x081f (xor 2)
            0xBF8C_0000, // s_waitcnt 0
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xD834_0000, 0x0000_0201, // ds_write_b32 v1, v2
            0xBF81_0000, // s_endpgm
        ];
        let native = crate::NativeProgram {
            stage: crate::HwStage::Cs,
            wave64: true,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: crate::StageIo::Cs(crate::ComputeIo { rsrc2: 1 << 15, threads: [70, 1, 1] }),
            code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let mut tap = Tap { opt_preserved: false, sealed_gate: None };
        run(b"", &native, options(caps(Width::W64, true)), &mut tap).unwrap();
        assert!(tap.opt_preserved, "LaunchGates must preserve Select(LaneBit(EntryExec), x, 0) for Swizzle");
        assert_eq!(tap.sealed_gate, Some(FetchGate::launched(0)));

        // 2) PS: intra-quad swizzles seal as Run; cross-quad swizzle preserves launch gate and seals as Launched(0); Bits(0) satisfies zero_where_unlaunched.
        for (pattern, expected_gate) in [
            (0x041f_u16, FetchGate::RUN),
            (0x801b_u16, FetchGate::RUN),
            (0x101f_u16, FetchGate::launched(0)),
        ] {
            let mut b = Build::ps(Width::W32);
            let x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
            let bit = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[ValueId(0)])));
            let zero = b.value(0, Ty::U32, Op::Bits(0));
            assert!(zero_where_unlaunched(&b.m, zero), "Bits(0) is zero in every unlaunched lane");
            let gated = b.value(0, Ty::U32, Op::Select { condition: bit, yes: x, no: zero });
            let swiz = b.value(0, Ty::U32, Op::Lane(LaneOp::Swizzle(pattern), args(&[gated])));
            b.effect(0, |after| export(after, swiz));
            b.m.verify().unwrap();
            Optimize { optional: true }.run_observed(&mut b.m, 0, &mut ()).unwrap();
            let src = b.m.values.iter().find_map(|v| match &v.op {
                Op::Lane(LaneOp::Swizzle(p), a) if *p == pattern => Some(a.as_slice()[0]),
                _ => None,
            }).expect("PS swizzle survives opt");
            assert!(zero_where_unlaunched(&b.m, src), "PS swizzle {pattern:#x} keeps launch gate");
            let plan = WavePlan::seal(CertifiedRoute::certify_selected(b.m, options(caps(Width::W32, true))).unwrap());
            plan.host().verify().unwrap();
            let gate = plan.module().values.iter().find_map(|v| match &v.op {
                Op::Host(HostOp::LaneFetch { op: LaneOp::Swizzle(p), gate, .. }) if *p == pattern => Some(*gate),
                _ => None,
            });
            assert_eq!(gate, Some(expected_gate), "PS swizzle {pattern:#x}");
            let enc = Emitter.encode(&plan).unwrap();
            plan.check_emission(&enc).unwrap();
            if crate::spirv_val::is_available_for("vulkan1.3") {
                crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
            }
        }
    }

    /// Wave64 `ds_cmpst_rtn_f32` at `(lane & 28)`: lanes share dwords, so lane pairs serve them through the serial CAS loop.
    #[test]
    fn shared_float_compare_swap_translates_on_lane_pairs() {
        use super::super::super::driver::{Observer, run};
        use super::super::super::host::HostModule;
        use super::super::super::ir::Width;
        use super::super::super::wave::build::{caps, paired};
        struct Tap(Vec<Op>);
        impl Observer for Tap {
            fn lowered(&mut self, host: &HostModule) {
                let at = |v: super::super::super::ir::ValueId| host.module.values[v.index()].op.clone();
                self.0 = host.lowered_serial_atomics.iter().map(|s| at(s.host_atomic)).collect();
            }
        }
        let code: [u32; 9] = [
            0x3602_009C, // v_and_b32 v1, 28, v0
            0x7E04_02F2, // v_mov_b32 v2, 1.0
            0xD8C4_0000, 0x0302_0001, // ds_cmpst_rtn_f32 v3, v1, v0, v2
            0xBF8C_0000, // s_waitcnt 0
            0x3408_0082, // v_lshlrev_b32 v4, 2, v0
            0xD834_0100, 0x0000_0304, // ds_write_b32 v4, v3 offset:256
            0xBF81_0000, // s_endpgm
        ];
        let native = crate::NativeProgram {
            stage: crate::HwStage::Cs,
            wave64: true,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: crate::StageIo::Cs(crate::ComputeIo { rsrc2: 1 << 15, threads: [64, 1, 1] }),
            code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let mut tap = Tap(Vec::new());
        run(b"", &native, paired(caps(Width::W32, true)), &mut tap).unwrap_or_else(|e| panic!("{e:?}"));
        let [Op::Mem(a)] = tap.0.as_slice() else { panic!("one serial atomic, got {:?}", tap.0) };
        assert_eq!(a.op, MemOp::Atomic { op: AtomicOp::FCmpSwap, returns: true });
    }

    #[test]
    fn every_corpus_ds_mnemonic_parses() {
        let table = [
            ("ds_read_b32", MemOp::Load, false),
            ("ds_read2_b32", MemOp::Load, true),
            ("ds_read2st64_b32", MemOp::Load, true),
            ("ds_write_b32", MemOp::Store, false),
            ("ds_write2_b32", MemOp::Store, true),
            ("ds_write2st64_b32", MemOp::Store, true),
            ("ds_read_u16", MemOp::Load, false),
            ("ds_read_u16_d16_hi", MemOp::Load, false),
            ("ds_write_b16", MemOp::Store, false),
            ("ds_write_b16_d16_hi", MemOp::Store, false),
        ];
        for (name, op, pair) in table {
            let d = ds(name).unwrap_or_else(|| panic!("{name}"));
            assert_eq!((d.op, d.pair), (op, pair), "{name}");
        }
        assert_eq!(ds("ds_read2st64_b32").unwrap().scale, 256);
        assert_eq!(ds("ds_read2_b32").unwrap().scale, 4);
        let hi = ds("ds_read_u16_d16_hi").unwrap();
        assert!(hi.hi && hi.d16 && hi.bits == 16);
        for (name, op, returns) in [
            ("ds_add_u32", AtomicOp::Add, false),
            ("ds_add_rtn_u32", AtomicOp::Add, true),
            ("ds_max_u32", AtomicOp::UMax, false),
            ("ds_min_u32", AtomicOp::UMin, false),
            ("ds_max_i32", AtomicOp::SMax, false),
            ("ds_or_b32", AtomicOp::Or, false),
            ("ds_and_b32", AtomicOp::And, false),
            ("ds_wrxchg_rtn_b32", AtomicOp::Swap, true),
            ("ds_cmpst_rtn_b32", AtomicOp::CmpSwap, true),
            ("ds_cmpst_b64", AtomicOp::CmpSwap, false),
            ("ds_cmpst_f32", AtomicOp::FCmpSwap, false),
            ("ds_cmpst_rtn_f32", AtomicOp::FCmpSwap, true),
            ("ds_min_f32", AtomicOp::FMin, false),
            ("ds_max_rtn_f32", AtomicOp::FMax, true),
            ("ds_add_f32", AtomicOp::FAdd, false),
        ] {
            assert_eq!(
                ds(name).map(|d| d.op),
                Some(MemOp::Atomic { op, returns }),
                "{name}"
            );
        }
        for name in [
            "ds_gws_init", "ds_cmpst_f64", "ds_cmpst_rtn_f64", "ds_min_f64", "ds_max_rtn_f64", "ds_mskor_b32", "ds_rsub_u32",
            "ds_wrap_rtn_b32", "ds_read_i8", "ds_read_u8", "ds_write_b8",
        ] {
            assert!(ds(name).is_none(), "{name} has no lowering and must refuse");
        }
        for (name, signed) in [
            ("ds_read_i16", true),
            ("ds_read_u16", false),
            ("ds_read_u16_d16", false),
            ("ds_read_u16_d16_hi", false),
        ] {
            assert_eq!(ds(name).map(|d| (d.bits, d.signed)), Some((16, signed)), "{name}");
        }
    }
}
