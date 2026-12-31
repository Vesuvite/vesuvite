mod admission;
mod control_flow;
mod exec_ssa;
mod modes_and_corpus;

use super::admit::{DefClass, DefClasses, Operand, Owner, Reg, Want, admit, owner_of, plan};
use super::lifter_scan::Lifter;
use super::regions::{GuestBlock, GuestTerm, Kind, Term};
use super::skeleton::{Def, Site, SiteId, Skeleton, slot_ty};
use super::ssa_types::Node;
use super::super::cfg::{StructuredNode, Terminator};
use super::super::contracts::{Phase, Refusal, SpirvProfile, TargetCaps, V2Error, V2Options, refuse};
use super::super::ir::{Args, BarrierScope, CmpOp, FxSet, Input, IntOp, IoAccess, IoOp, MaskOp, Module, Op, Rounding, Scalar, SysValue, Ty, ValueId, Width};
use super::super::lift_io::AbiReg;
use super::*;
use crate::{ComputeIo, ExportPatch, HwStage, NativeProgram, RootParam, RootType, StageIo, Usage, VsInput, gfx10};
use gfx10::Encoding as E;

const END: u32 = 0xBF81_0000;
const NOP: u32 = 0xBF80_0000;
const V: u32 = 256;

fn sopp(op: u32, imm: i16) -> u32 {
    0xBF80_0000 | op << 16 | u32::from(imm as u16)
}
fn sop1(op: u32, dst: u32, src: u32) -> u32 {
    0xBE80_0000 | dst << 16 | op << 8 | src
}
fn sop2(op: u32, dst: u32, a: u32, b: u32) -> u32 {
    0x8000_0000 | op << 23 | dst << 16 | b << 8 | a
}
fn sopc(op: u32, a: u32, b: u32) -> u32 {
    0xBF00_0000 | op << 16 | b << 8 | a
}
fn sopk(op: u32, dst: u32, imm: u16) -> u32 {
    0xB000_0000 | op << 23 | dst << 16 | u32::from(imm)
}
fn vop1(op: u32, vdst: u32, src: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src
}
fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | vdst << 17 | vsrc1 << 9 | src0
}
fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | op << 17 | vsrc1 << 9 | src0
}
fn vop3(op: u32, vdst: u32, s: [u32; 3]) -> [u32; 2] {
    [0xD400_0000 | op << 16 | vdst, s[0] | s[1] << 9 | s[2] << 18]
}
fn exp(target: u32, compr: bool, en: u32, srcs: [u32; 4]) -> [u32; 2] {
    [
        0xF800_0000 | 1 << 12 | 1 << 11 | u32::from(compr) << 10 | target << 4 | en,
        srcs[0] | srcs[1] << 8 | srcs[2] << 16 | srcs[3] << 24,
    ]
}
fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn program(stage: HwStage, wave64: bool, io: StageIo, words: &[u32]) -> NativeProgram {
    NativeProgram {
        stage,
        wave64,
        vgprs: 16,
        layout: Vec::new(),
        used: Vec::new(),
        io,
        code: bytes(words),
    }
}
fn cs(wave64: bool, words: &[u32]) -> NativeProgram {
    let io = StageIo::Cs(ComputeIo {
        rsrc2: 0,
        threads: [64, 1, 1],
    });
    program(HwStage::Cs, wave64, io, words)
}
fn ps(patches: Vec<ExportPatch>, words: &[u32]) -> NativeProgram {
    let io = StageIo::Ps {
        inputs: Vec::new(),
        input_addr: 0,
        db_shader_control: 0,
        patches,
    };
    program(HwStage::Ps, true, io, words)
}
fn options() -> V2Options {
    V2Options::for_tests(TargetCaps { profile: SpirvProfile::new(true, false, true, false, false, false), ..TargetCaps::for_tests(Width::W32) })
}

/// No register is hardware-initialized: every read before a write is `Bits(0)`.
struct Zero;
impl EntryValues for Zero {
    fn value(
        &self,
        _: AbiReg,
        _: &mut dyn FnMut(Ty, Op) -> ValueId,
    ) -> Result<Option<ValueId>, V2Error> {
        Ok(None)
    }
}

/// `v1` holds a system value v2 cannot reproduce; every other register reads `Bits(0)`.
struct RefuseV1;
impl EntryValues for RefuseV1 {
    fn value(
        &self,
        reg: AbiReg,
        _: &mut dyn FnMut(Ty, Op) -> ValueId,
    ) -> Result<Option<ValueId>, V2Error> {
        if reg == AbiReg::Vgpr(1) {
            return Err(refuse(Phase::Lift, "test v1 system value"));
        }
        Ok(None)
    }
}

fn lift(n: &NativeProgram) -> Result<Skeleton, V2Error> {
    lift_entry(n, &Zero)
}

fn lift_entry(n: &NativeProgram, entry: &dyn EntryValues) -> Result<Skeleton, V2Error> {
    let code = gfx10::decode(&n.code)?;
    let options = options();
    let raw = LiftInput {
        container: &[],
        native: n,
        instructions: &code,
        options: &options,
    };
    LiftCfg.lift_with(&raw, entry)
}

fn refusal(r: Result<Skeleton, V2Error>) -> Refusal {
    match r {
        Err(V2Error::Refused(r)) => r,
        Err(e) => panic!("{e:?}"),
        Ok(_) => panic!("lifted"),
    }
}

fn site_at(s: &Skeleton, offset: usize) -> &Site {
    s.sites
        .iter()
        .find(|x| x.offset == offset)
        .unwrap_or_else(|| panic!("no site at {offset}"))
}
fn def_of(site: &Site, o: Operand) -> ValueId {
    site.defs.iter().find(|d| d.operand == o).unwrap().value
}
fn use_of(site: &Site, o: Operand) -> ValueId {
    site.uses.iter().find(|u| u.operand == o).unwrap().value
}
fn op(s: &Skeleton, v: ValueId) -> &Op {
    &s.module.values[v.index()].op
}
/// Look through A's retype demands to the value they view.
fn strip(s: &Skeleton, mut v: ValueId) -> ValueId {
    while let Op::Bitcast(x) = op(s, v) {
        v = *x;
    }
    v
}
fn arg(s: &Skeleton, v: ValueId, k: usize) -> ValueId {
    match op(s, v) {
        Op::Mask(_, a) => strip(s, a.as_slice()[k]),
        other => panic!("{other:?}"),
    }
}
fn lane_select(s: &Skeleton, site: &Site) -> Option<(ValueId, ValueId, ValueId)> {
    site.prelude.iter().find_map(|&v| match op(s, v) {
        Op::Select { condition, yes, no } => Some((*condition, *yes, *no)),
        _ => None,
    })
}

/// Fill every B/C/D slot with a typed placeholder, then seal and fully verify.
fn sealed(mut s: Skeleton) -> Module {
    for k in 0..s.sites.len() {
        for who in [Owner::B, Owner::C, Owner::D] {
            let defs: Vec<Def> = s.sites[k]
                .defs
                .iter()
                .filter(|d| d.owner == who)
                .copied()
                .collect();
            let mut cx = s.cx(SiteId(k as u32), who);
            for d in defs {
                cx.fill(d.operand, slot_ty(d.class, d.dwords), Op::Bits(0))
                    .unwrap();
            }
            while let Ok(slot) = cx.next_effect() {
                let lanes = cx.exec();
                let io = IoAccess {
                    after: slot.after,
                    op: IoOp::Barrier {
                        scope: BarrierScope::Workgroup,
                    },
                    lanes,
                    guard: None,
                };
                cx.fill_effect(Op::Io(Box::new(io))).unwrap();
            }
        }
    }
    s.seal().unwrap_or_else(|e| panic!("{e:?}"))
}

fn named(enc: E, name: &str) -> gfx10::Instruction {
    (0..1024u16)
        .map(|opcode| gfx10::Instruction {
            offset: 0,
            encoding: enc,
            opcode,
            words: vec![0; 4],
        })
        .find(|i| i.name() == Some(name))
        .unwrap_or_else(|| panic!("{enc:?} {name}"))
}

fn decoded(words: &[u32], w64: bool) -> (gfx10::Instruction, gfx10::Fields) {
    let mut all = words.to_vec();
    all.push(END);
    let code = gfx10::decode(&bytes(&all)).unwrap();
    (code[0].clone(), code[0].fields(w64))
}


fn check_dispatch_routes(l: &Lifter, guest: &[GuestBlock]) {
    let mut path = Vec::new();
    let mut check = |mut b: usize, target: usize| {
        path.clear();
        loop {
            assert!(path.len() < l.layout.blocks.len());
            path.push(b);
            let block = l.layout.blocks[b];
            match block.kind {
                Kind::Guest(g) => return assert_eq!(g, target),
                Kind::Return => return assert!(guest[target].terminal),
                Kind::Dispatch(_) => {
                    let Term::If { yes, no } = block.term else { panic!() };
                    let mut value = l.blocks[b].cond.unwrap().1.unwrap();
                    let mut end = path.len();
                    let condition = loop {
                        let node = l.resolve(value).node;
                        match l.nodes[node as usize] {
                            Node::Const(v) => break v != 0,
                            Node::Phi { block } => {
                                end = path[..end].iter().rposition(|&x| x == block).unwrap();
                                let arm = l.preds[block].iter()
                                    .position(|e| e.from.0 == path[end - 1]).unwrap();
                                value = l.phis[&node][arm];
                            }
                            _ => panic!("unexpected dispatch input"),
                        }
                    };
                    b = if condition { yes } else { no };
                }
                _ => b = block.term.targets().next().unwrap(),
            }
        }
    };
    check(0, 0);
    for block in &l.layout.blocks {
        let Kind::Guest(g) = block.kind else { continue };
        match (guest[g].term, block.term) {
            (GuestTerm::If { yes, no }, Term::If { yes: y, no: n }) => {
                check(y, yes);
                check(n, no);
            }
            (GuestTerm::Jump(t), Term::Return) => assert!(guest[t].terminal),
            (GuestTerm::Jump(t), term) => check(term.targets().next().unwrap(), t),
            (GuestTerm::Stop, Term::Return) => {}
            other => panic!("unexpected guest edge {other:?}"),
        }
    }
}
