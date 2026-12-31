mod corpus_and_root;
mod desc_words;
mod formats_and_buffer;
mod image_ds_rt;
mod joins_and_bda;
mod smem_getpc;
mod unsynced;

use super::super::cfg::{Block, BlockId, Edge, EdgeId, StructuredNode, Terminator};
use super::super::contracts::{SpirvProfile, TargetCaps, V2Error, V2Options};
use super::super::ir::{
    Address, AtomicOp, CmpOp, CvtOp, DescKind, DescWord, DescriptorArm, EffectId, ExecMask, ImageDim, ImageOp,
    ImageShape,
    Input, IntOp, Interface, LaneOp, LodMode, MaskOp, MemAccess, MemOp, MemSpace, Module, Op,
    ResourceProvenance, SampleKind, Scalar, SysValue, TableBounds, Ty, Value, ValueId, Width,
};
use super::super::lift_cfg::{ModeState, SiteId, SiteSpec, Skeleton, Use};
use super::*;
use crate::{HwStage, ResourceType, RootParam, RootType, UsedResource};
use std::collections::HashMap;

const NULL: u32 = 125;

fn native() -> NativeProgram {
    let param = |root, user_data, slot| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot,
    };
    let range = |kind, root, at, dwords, user_data, slot| UsedResource {
        kind,
        root,
        table_offset_dwords: at,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data,
        slot,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![
            param(RootType::Table, 0, 0),
            param(RootType::Descriptor, 2, 1),
            param(RootType::ResourceHeap, 4, 2),
            param(RootType::Table, 6, 3),
        ],
        used: vec![
            range(ResourceType::Srv, RootType::Table, 0, 8, 0, 0),
            range(ResourceType::Cbv, RootType::Table, 8, 4, 0, 0),
            range(ResourceType::Uav, RootType::Table, 24, 4, 0, 0),
            range(ResourceType::Cbv, RootType::Descriptor, 0, 4, 2, 1),
            range(ResourceType::Sampler, RootType::Table, 0, 4, 6, 3),
        ],
        io: crate::StageIo::None,
        code: Vec::new(),
    }
}

fn options() -> V2Options {
    V2Options::for_tests(TargetCaps { profile: SpirvProfile::new(true, false, false, false, false, false), ..TargetCaps::for_tests(Width::W32) })
}

fn v(ty: Ty, op: Op) -> Value {
    Value {
        offset: 0,
        ty,
        op,
        guard: None,
    }
}

/// Placeholder for site `k`'s result definition.
fn def(k: u32) -> ValueId {
    ValueId(u32::MAX - 2 * k)
}

/// Placeholder for site `k`'s last effect slot.
fn tail(k: u32) -> ValueId {
    ValueId(u32::MAX - 2 * k - 1)
}

/// Shared entry values: 0 exec, 1 effect, 2 table root, 3 zero, 4 table pointer, 5/6 root address, 7 root pointer, 8 root records, 9 root flags (OOB 3), 10 root V#, 11 s5, 12 v0.
fn base(stage_values: &mut Vec<Value>) {
    let u = |n| Op::Input(Input::UserSgpr(n));
    stage_values.extend([
        v(Ty::Mask, Op::EntryExec),
        v(Ty::Effect, Op::EntryEffect),
        v(Ty::U32, u(0)),
        v(Ty::U32, Op::Bits(0)),
        v(Ty::U64, Op::Compose(vec![ValueId(2), ValueId(3)])),
        v(Ty::U32, u(2)),
        v(Ty::U32, u(3)),
        v(Ty::U64, Op::Compose(vec![ValueId(5), ValueId(6)])),
        v(Ty::U32, u(7)),
        v(Ty::U32, Op::Bits(3 << 28)),
        v(
            Ty::V(Scalar::U32, 4),
            Op::Compose(vec![ValueId(5), ValueId(6), ValueId(8), ValueId(9)]),
        ),
        v(Ty::U32, u(5)),
        v(Ty::U32, u(9)),
    ]);
}

fn module(blocks: Vec<Block>, values: Vec<Value>) -> Module {
    Module {
        stage: HwStage::Cs,
        guest: Width::W32,
        entry: BlockId(0),
        blocks,
        values,
        regions: vec![StructuredNode::Return(BlockId(0))],
        workgroup_size: Some([64, 1, 1]),
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    }
}

/// The 64-bit root of sampler table slot 3 (user data 6), placed in block 0.
fn sampler_table_root(m: &mut Module) -> ValueId {
    let lo = ValueId(m.values.len() as u32);
    m.values.push(v(Ty::U32, Op::Input(Input::UserSgpr(6))));
    m.values.push(v(Ty::U64, Op::Compose(vec![lo, ValueId(3)])));
    let root = ValueId(lo.0 + 1);
    m.blocks[0].instructions.extend([lo, root]);
    root
}

fn one_block() -> Module {
    let mut values = Vec::new();
    base(&mut values);
    let list = (0..values.len() as u32).map(ValueId).collect();
    module(
        vec![Block::new(ExecMask(ValueId(0)), list, Terminator::Return)],
        values,
    )
}

fn decode(words: &[u32]) -> (gfx10::Instruction, Fields) {
    let bytes: Vec<u8> = words
        .iter()
        .chain(&[0xbf81_0000])
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let code = gfx10::decode(&bytes).unwrap();
    let fields = code[0].fields(false);
    (code[0].clone(), fields)
}

struct Site {
    words: Vec<u32>,
    block: usize,
    uses: Vec<(Operand, ValueId)>,
    after: ValueId,
}

fn site(words: &[u32], uses: &[(Operand, ValueId)], after: ValueId) -> Site {
    Site {
        words: words.to_vec(),
        block: 0,
        uses: uses.to_vec(),
        after,
    }
}

/// Reserve every site from C's own admission rows, resolving placeholders to slot ids.
fn build(mut m: Module, sites: Vec<Site>) -> (Skeleton, Vec<SiteId>) {
    let code: Vec<_> = sites.iter().map(|s| decode(&s.words)).collect();
    let admissions: Vec<Admission> = code
        .iter()
        .map(|(i, f)| admission(i, f).unwrap_or_else(|| panic!("{:?} not admitted", i.name())))
        .collect();
    let mut map = HashMap::new();
    let mut next = m.values.len() as u32;
    for (k, a) in admissions.iter().enumerate() {
        if !a.defs.is_empty() {
            map.insert(def(k as u32), ValueId(next));
        }
        next += a.defs.len() as u32;
        next += a.effects.len() as u32;
        if !a.effects.is_empty() {
            map.insert(tail(k as u32), ValueId(next - 1));
        }
    }
    let resolve = |x: ValueId| *map.get(&x).unwrap_or(&x);
    m.for_each_use_mut(|_, x| *x = resolve(*x));
    let mut s = Skeleton::new(m, code.clone());
    let mut ids = Vec::new();
    for (k, (site, a)) in sites.iter().zip(&admissions).enumerate() {
        let mut roles: Vec<Operand> = site.uses.iter().map(|u| u.0).collect();
        let mut want = a.uses.clone();
        roles.sort_by_key(|r| format!("{r:?}"));
        want.sort_by_key(|r| format!("{r:?}"));
        assert_eq!(roles, want, "site {k} uses must match C's operand roles");
        let id = s
            .add_site(SiteSpec {
                block: BlockId(site.block),
                inst: k as u32,
                exec: ExecMask(ValueId(0)),
                mode: ModeState::CONSOLE_ENTRY,
                uses: site
                    .uses
                    .iter()
                    .map(|&(operand, value)| Use {
                        operand,
                        value: resolve(value),
                    })
                    .collect(),
                defs: &a.defs,
                effects: &a.effects,
                after: Some(EffectId(resolve(site.after))),
            })
            .unwrap();
        ids.push(id);
    }
    (s, ids)
}

fn lift(s: Skeleton) -> Result<Skeleton, V2Error> {
    let n = native();
    let o = options();
    LiftMem.lift(
        &LiftInput {
            container: &[],
            native: &n,
            instructions: &[],
            options: &o,
        },
        s,
    )
}

/// A compute program of `words` then `table`, lifted by A, B and C and sealed.
fn pipeline(words: &[u32], table: &[u32]) -> Result<Module, V2Error> {
    let mut n = native();
    n.io = crate::StageIo::Cs(crate::ComputeIo {
        rsrc2: 8 << 1,
        threads: [64, 1, 1],
    });
    n.code = words.iter().chain(table).flat_map(|w| w.to_le_bytes()).collect();
    let instructions = gfx10::decode(&n.code)?;
    let o = options();
    let raw = LiftInput {
        container: &[],
        native: &n,
        instructions: &instructions,
        options: &o,
    };
    let s = super::super::lift_cfg::LiftCfg.lift(&raw, ())?;
    let s = super::super::lift_alu::LiftAlu.lift(&raw, s)?;
    LiftMem.lift(&raw, s)?.seal()
}

fn mems(m: &Module) -> Vec<(ValueId, MemAccess)> {
    m.values
        .iter()
        .enumerate()
        .filter_map(|(i, v)| match &v.op {
            Op::Mem(a) => Some((ValueId(i as u32), (**a).clone())),
            _ => None,
        })
        .collect()
}

fn op(m: &Module, x: ValueId) -> &Op {
    &m.values[x.index()].op
}

fn obligation(r: Result<Skeleton, V2Error>) -> &'static str {
    match r {
        Err(V2Error::Refused(r)) => r.obligation,
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("lift accepted"),
    }
}

fn smem(op: u32, sdata: u32, sbase: u32, offset: i32, soffset: u32) -> [u32; 2] {
    [
        0x3d << 26 | op << 18 | sdata << 6 | sbase >> 1,
        (offset as u32) & 0x1f_ffff | soffset << 25,
    ]
}

fn mubuf(
    op: u32,
    offen: bool,
    idxen: bool,
    imm: u32,
    vaddr: u32,
    vdata: u32,
    srsrc: u32,
) -> [u32; 2] {
    [
        0x38 << 26
            | (op & 0x7f) << 18
            | (op >> 7) << 25
            | u32::from(idxen) << 13
            | u32::from(offen) << 12
            | imm,
        vaddr | vdata << 8 | (srsrc / 4) << 16 | NULL << 24,
    ]
}

fn ds(
    op: u32,
    offset0: u32,
    offset1: u32,
    addr: u32,
    data0: u32,
    data1: u32,
    vdst: u32,
) -> [u32; 2] {
    [
        0x36 << 26 | op << 18 | offset1 << 8 | offset0,
        addr | data0 << 8 | data1 << 16 | vdst << 24,
    ]
}

fn desc_of(m: &Module, d: ValueId) -> (ResourceProvenance, Ty) {
    match op(m, d) {
        Op::Descriptor(p) => (p.clone(), m.values[d.index()].ty),
        other => panic!("not a descriptor: {other:?}"),
    }
}

const ENDPGM: u32 = 0xBF81_0000;

fn eval(m: &Module, env: &HashMap<ValueId, u128>, x: ValueId) -> u128 {
    let value = &m.values[x.index()];
    let bits = value.ty.bits().unwrap_or(1);
    let mask = |b: u32| {
        if b >= 128 {
            u128::MAX
        } else {
            (1u128 << b) - 1
        }
    };
    let r = match &value.op {
        Op::Bits(b) => u128::from(*b),
        Op::Compose(parts) => {
            let mut out = 0u128;
            let mut at = 0;
            for &p in parts {
                out |= eval(m, env, p) << at;
                at += m.values[p.index()].ty.bits().unwrap();
            }
            out
        }
        Op::Extract { value: from, index } => match op(m, *from) {
            Op::Compose(parts) if parts.iter().all(|p| m.values[p.index()].ty.bits() == Some(bits)) => {
                eval(m, env, parts[usize::from(*index)])
            }
            _ => eval(m, env, *from) >> (u32::from(*index) * bits),
        },
        Op::Bitcast(y) => eval(m, env, *y),
        Op::Select { condition, yes, no } => {
            if eval(m, env, *condition) & 1 == 1 {
                eval(m, env, *yes)
            } else {
                eval(m, env, *no)
            }
        }
        Op::Int(int, args) => {
            let a: Vec<u128> = args.as_slice().iter().map(|&y| eval(m, env, y)).collect();
            let w = m.values[args.as_slice()[0].index()].ty.bits().unwrap();
            let sx = |v: u128| ((v << (128 - w)) as i128) >> (128 - w);
            match int {
                IntOp::Add => a[0].wrapping_add(a[1]),
                IntOp::Sub => a[0].wrapping_sub(a[1]),
                IntOp::Max { signed: true } => sx(a[0]).max(sx(a[1])) as u128,
                IntOp::SignExtend { from } => {
                    let s = 128 - u32::from(*from);
                    (((a[0] << s) as i128) >> s) as u128
                }
                IntOp::FindMsb { signed: false } => match a[0] as u32 {
                    0 => u128::from(u32::MAX),
                    x => u128::from(31 - x.leading_zeros()),
                },
                IntOp::Mul => a[0].wrapping_mul(a[1]),
                IntOp::And => a[0] & a[1],
                IntOp::Or => a[0] | a[1],
                IntOp::Shl => a[0] << a[1],
                IntOp::Lshr => a[0] >> a[1],
                IntOp::Cmp { op, signed } => {
                    let (x, y) = if *signed {
                        (sx(a[0]), sx(a[1]))
                    } else {
                        (a[0] as i128, a[1] as i128)
                    };
                    u128::from(match op {
                        CmpOp::Lt => x < y,
                        CmpOp::Le => x <= y,
                        CmpOp::Ge => x >= y,
                        CmpOp::Gt => x > y,
                        CmpOp::Eq => x == y,
                        CmpOp::Lg => x != y,
                        other => panic!("{other:?}"),
                    })
                }
                other => panic!("{other:?}"),
            }
        }
        Op::Cvt(CvtOp::FromInt { signed }, args, _) => {
            let x = eval(m, env, args.as_slice()[0]) as u32;
            let f = if *signed { x as i32 as f32 } else { x as f32 };
            u128::from(f.to_bits())
        }
        Op::Cvt(CvtOp::FromNorm { den, signed }, args, _) => {
            let x = eval(m, env, args.as_slice()[0]) as u32;
            let a = if *signed { f64::from(x as i32) } else { f64::from(x) };
            assert!(a.abs() <= f64::from(*den), "{a} over {den}");
            u128::from(((a / f64::from(*den)) as f32).to_bits())
        }
        Op::Cvt(CvtOp::FromHalfBits, args, _) => {
            let h = eval(m, env, args.as_slice()[0]) as u32;
            let (sign, e, mant) = ((h & 0x8000) << 16, h >> 10 & 0x1f, h & 0x3ff);
            u128::from(
                sign | match e {
                    0 => (mant as f32 * 2f32.powi(-24)).to_bits(),
                    0x1f => 0x7f80_0000 | mant << 13,
                    _ => (e + 112) << 23 | mant << 13,
                },
            )
        }
        _ => *env
            .get(&x)
            .unwrap_or_else(|| panic!("no value for {x:?}: {:?}", value.op)),
    };
    r & mask(bits)
}

fn count(m: &Module, f: impl Fn(&Op) -> bool) -> usize {
    m.values.iter().filter(|v| f(&v.op)).count()
}


fn with_soffset(mut w: [u32; 2], soffset: u32) -> [u32; 2] {
    w[1] = w[1] & 0x00ff_ffff | soffset << 24;
    w
}

