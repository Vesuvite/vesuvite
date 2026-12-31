//! B: arithmetic lifting into definition slots owned by B.
pub(in crate::v2) mod mode;
mod operands;
mod packed;
mod scalar;
mod vector;
#[cfg(test)]
pub(super) mod harness;

use super::contracts::{LiftInput, LiftStage, Phase, V2Error};
use super::ir::{
    Args, CmpOp, DppCtrl, IntOp, LaneOp, MaskOp, Op, QuadPerm, Ty, ValueId, Width,
};
use super::lift_cfg::{
    DefClass, Implicit, ModeState, Operand, Owner, SiteCx, Skeleton, mode_denorm_bits,
};
use crate::gfx10::{Dpp, Encoding, Fields, NULL, Operand as Field, Sdwa};

type R<T> = Result<T, V2Error>;

pub struct LiftAlu;

impl LiftStage for LiftAlu {
    type Input = Skeleton;
    type Output = Skeleton;
    /// B reads nothing from `raw`: host width, options and metadata never change arithmetic.
    fn lift(&self, _raw: &LiftInput<'_>, input: Skeleton) -> Result<Skeleton, V2Error> {
        lift_skeleton(input)
    }
}

/// Fill every definition slot owned by B, site by site, then prove none is left.
pub(super) fn lift_skeleton(mut s: Skeleton) -> R<Skeleton> {
    let guest = s.module().guest;
    let sites: Vec<_> = s.sites_for(Owner::B).collect();
    let mut owned = Vec::with_capacity(4);
    for id in sites {
        let site = s
            .site(id)
            .ok_or_else(|| super::contracts::refuse(Phase::Lift, "an unknown site"))?;
        if site.effects.iter().any(|e| e.owner == Owner::B) {
            return Err(refuse_at(site.offset, "B owns no effects"));
        }
        owned.clear();
        owned.extend(
            site.defs
                .iter()
                .filter(|d| d.owner == Owner::B)
                .map(|d| Owned {
                    operand: d.operand,
                    class: d.class,
                    dwords: d.dwords,
                    value: d.value,
                }),
        );
        let offset = site.offset;
        {
            let mut alu = Alu::new(s.cx(id, Owner::B), guest, &owned)?;
            alu.lift()?;
        }
        let values = &s.module().values;
        if owned
            .iter()
            .any(|d| matches!(values[d.value.index()].op, Op::Slot(_)))
        {
            return Err(refuse_at(offset, "definition owned by B has no arithmetic meaning"));
        }
    }
    Ok(s)
}

fn refuse_at(offset: usize, obligation: &'static str) -> V2Error {
    V2Error::Refused(super::contracts::Refusal {
        phase: Phase::Lift,
        offset: Some(offset),
        obligation,
        pass: None,
    })
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Owned {
    pub operand: Operand,
    pub class: DefClass,
    pub dwords: u8,
    value: ValueId,
}

/// How a constant source is encoded for the consuming operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Enc {
    /// 32-bit integer or raw bits; float inline constants are FP32 encodings.
    B32,
    /// The 32-bit image a 16-bit float operand selects a half from (FP16 encodings).
    H16,
    /// The 32-bit image a 16-bit integer operand selects a half from.
    I16,
    /// 64-bit integer; literals zero-extend.
    U64,
    /// 64-bit integer; literals sign-extend.
    I64,
    /// 64-bit float; literals fill the high dword.
    F64,
}

const F32_INLINE: [u32; 9] = [
    0x3F00_0000,
    0xBF00_0000,
    0x3F80_0000,
    0xBF80_0000,
    0x4000_0000,
    0xC000_0000,
    0x4080_0000,
    0xC080_0000,
    0x3E22_F983,
];
const F16_INLINE: [u16; 9] = [
    0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118,
];
const F64_INLINE: [u64; 9] = [
    0x3FE0_0000_0000_0000,
    0xBFE0_0000_0000_0000,
    0x3FF0_0000_0000_0000,
    0xBFF0_0000_0000_0000,
    0x4000_0000_0000_0000,
    0xC000_0000_0000_0000,
    0x4010_0000_0000_0000,
    0xC010_0000_0000_0000,
    0x3FC4_5F30_6DC9_C882,
];

/// Bits of a constant source under `enc`; `Ok(None)` for registers and dynamic specials.
pub(super) fn constant(f: Field, enc: Enc) -> Result<Option<u64>, &'static str> {
    Ok(Some(match f {
        Field::Scalar { code: NULL, .. } => 0,
        Field::Scalar { .. } | Field::Vector { .. } | Field::Const(251..=254) => return Ok(None),
        Field::Const(c @ 128..=208) => {
            let v = if c <= 192 {
                i64::from(c) - 128
            } else {
                192 - i64::from(c)
            };
            match enc {
                Enc::B32 | Enc::H16 | Enc::I16 => u64::from(v as u32),
                Enc::U64 | Enc::I64 => v as u64,
                Enc::F64 if v == 0 => 0,
                Enc::F64 => return Err("an integer inline constant on a 64-bit float operand"),
            }
        }
        Field::Const(c @ 240..=248) => {
            let i = usize::from(c - 240);
            match enc {
                Enc::B32 => u64::from(F32_INLINE[i]),
                Enc::H16 => u64::from(F16_INLINE[i]),
                Enc::U64 | Enc::I64 | Enc::F64 => F64_INLINE[i],
                Enc::I16 => return Err("a float inline constant on a 16-bit integer operand"),
            }
        }
        Field::Const(_) => return Err("a reserved operand code"),
        Field::Literal(x) => match enc {
            Enc::B32 | Enc::H16 | Enc::I16 | Enc::U64 => u64::from(x),
            Enc::I64 => i64::from(x as i32) as u64,
            Enc::F64 => u64::from(x) << 32,
        },
        Field::Attr { .. } => return Err("an attribute operand in arithmetic"),
    }))
}

fn is_reg(f: Field) -> bool {
    matches!(f, Field::Vector { .. })
        || matches!(f, Field::Scalar { code, .. } if code != NULL)
}

pub(super) fn all_lanes(guest: Width) -> u64 {
    match guest {
        Width::W32 => u64::from(u32::MAX),
        Width::W64 => u64::MAX,
    }
}

/// The DPP16 lane pattern; GFX10 has no wave shifts or row broadcasts.
fn dpp_ctrl(ctrl: u16) -> Option<DppCtrl> {
    let n = (ctrl & 15) as u8;
    Some(match ctrl {
        0x000..=0x0FF => DppCtrl::Quad(QuadPerm(std::array::from_fn(|i| {
            (ctrl >> (2 * i) & 3) as u8
        }))),
        0x101..=0x10F => DppCtrl::RowShl(n),
        0x111..=0x11F => DppCtrl::RowShr(n),
        0x121..=0x12F => DppCtrl::RowRor(n),
        0x140 => DppCtrl::RowMirror,
        0x141 => DppCtrl::RowHalfMirror,
        0x150..=0x15F => DppCtrl::RowShare(n),
        0x160..=0x16F => DppCtrl::RowXmask(n),
        _ => return None,
    })
}

/// Positional lane reads: every B-emitted lane op fetches inactive lanes; EXEC effects are explicit.
const fn dpp_read(ctrl: DppCtrl) -> LaneOp {
    LaneOp::Dpp {
        ctrl,
        row_mask: 0xF,
        bank_mask: 0xF,
        bound_ctrl: true,
        fetch_inactive: true,
    }
}

/// Copyable VALU modifier subset copied once per site without cloning `Valu::src`.
#[derive(Clone, Copy, Default)]
pub(super) struct ValuMods {
    pub neg: u8,
    pub abs: u8,
    pub neg_hi: u8,
    pub opsel: u8,
    pub opsel_hi: u8,
    pub clamp: bool,
    pub omod: u8,
    pub sdwa: Option<Sdwa>,
    pub dpp: Option<Dpp>,
}

/// One owner's arithmetic view of one site.
pub(super) struct Alu<'a> {
    cx: SiteCx<'a>,
    pub name: &'static str,
    pub enc: Encoding,
    pub guest: Width,
    pub mode: ModeState,
    /// `ModeState::bits` not proven at this site; read MODE through `mode_of`.
    unknown: u32,
    pub v: ValuMods,
    owned: &'a [Owned],
    /// DPP/permlane write enable (`Bool`), set while reading the permuted source.
    enable: Option<ValueId>,
}

impl<'a> Alu<'a> {
    fn new(cx: SiteCx<'a>, guest: Width, owned: &'a [Owned]) -> R<Self> {
        let inst = cx.inst();
        let enc = inst.encoding;
        let name = inst
            .name()
            .ok_or_else(|| cx.refuse(Phase::Lift, "an unnamed opcode"))?;
        let v = match cx.fields() {
            Fields::Valu(v) => ValuMods {
                neg: v.neg,
                abs: v.abs,
                neg_hi: v.neg_hi,
                opsel: v.opsel,
                opsel_hi: v.opsel_hi,
                clamp: v.clamp,
                omod: v.omod,
                sdwa: v.sdwa,
                dpp: v.dpp,
            },
            _ => ValuMods::default(),
        };
        let (mode, unknown) = cx.mode_lat();
        Ok(Self {
            cx,
            name,
            enc,
            guest,
            mode,
            unknown,
            v,
            owned,
            enable: None,
        })
    }

    fn lift(&mut self) -> R<()> {
        match self.enc {
            Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopc | Encoding::Sopk => scalar::lift(self),
            Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vop3 => vector::lift(self),
            Encoding::Vop3p => packed::lift(self),
            _ => Err(self.refuse("not an arithmetic encoding")),
        }
    }

    pub fn refuse(&self, why: &'static str) -> V2Error {
        self.cx.refuse(Phase::Lift, why)
    }

    pub fn push(&mut self, ty: Ty, op: Op) -> ValueId {
        self.cx.push(ty, op)
    }

    pub fn konst(&mut self, ty: Ty, bits: u64) -> ValueId {
        self.cx.konst(ty, bits)
    }

    pub fn int(&mut self, op: IntOp, ty: Ty, args: &[ValueId]) -> ValueId {
        self.push(ty, Op::Int(op, Args::new(args)))
    }

    pub fn mask(&mut self, op: MaskOp, ty: Ty, args: &[ValueId]) -> ValueId {
        self.push(ty, Op::Mask(op, Args::new(args)))
    }

    pub fn select(&mut self, ty: Ty, condition: ValueId, yes: ValueId, no: ValueId) -> ValueId {
        self.push(ty, Op::Select { condition, yes, no })
    }

    pub fn exec(&self) -> ValueId {
        self.cx.exec().0
    }

    pub fn owned(&self, o: Operand) -> Option<Owned> {
        self.owned.iter().copied().find(|d| d.operand == o)
    }

    /// The first operand among `roles` that B owns at this site.
    pub fn role(&self, roles: &[Operand]) -> Option<Owned> {
        roles.iter().find_map(|&o| self.owned(o))
    }

    /// Fill `o` when B owns it; results nobody defines are not materialized.
    pub fn put(&mut self, o: Operand, ty: Ty, op: Op) -> R<()> {
        if self.owned(o).is_some() {
            self.cx.fill(o, ty, op)?;
        }
        Ok(())
    }

    /// Fill `o` when B owns it and return its value; otherwise materialize the value for other results.
    pub fn produce(&mut self, o: Operand, ty: Ty, op: Op) -> R<ValueId> {
        if self.owned(o).is_some() {
            self.cx.fill(o, ty, op)
        } else {
            Ok(self.push(ty, op))
        }
    }

    pub fn read(&mut self, o: Operand, ty: Ty) -> R<ValueId> {
        self.cx.read(o, ty)
    }

    /// The destination register's value before this instruction (partial and conditional writes).
    pub fn old(&mut self, ty: Ty) -> R<ValueId> {
        self.read(Operand::Dst(0), ty)
    }

    pub fn field(&self, k: usize) -> R<Field> {
        let src = match self.cx.fields() {
            Fields::Valu(v) => &v.src,
            Fields::Sop { src, .. } => src,
            _ => return Err(self.refuse("not an arithmetic operand")),
        };
        src.get(k)
            .copied()
            .ok_or_else(|| self.refuse("a missing source operand"))
    }

    pub fn nsrc(&self) -> usize {
        match self.cx.fields() {
            Fields::Valu(v) => v.src.len(),
            Fields::Sop { src, .. } => src.len(),
            _ => 0,
        }
    }

    pub fn sop_imm(&self) -> Option<u16> {
        match self.cx.fields() {
            Fields::Sop { imm, .. } => *imm,
            _ => None,
        }
    }

    pub fn wants(&self, o: Operand) -> bool {
        self.owned(o).is_some()
    }

    /// SCC is written exactly when B owns it.
    pub fn wants_scc(&self) -> bool {
        self.wants(Operand::Implicit(Implicit::Scc))
    }

    pub fn put_scc(&mut self, op: Op) -> R<()> {
        self.put(Operand::Implicit(Implicit::Scc), Ty::BOOL, op)
    }

    pub fn scc(&mut self) -> R<ValueId> {
        self.read(Operand::Implicit(Implicit::Scc), Ty::BOOL)
    }

    pub fn cmp(&mut self, op: CmpOp, signed: bool, a: ValueId, b: ValueId) -> ValueId {
        self.int(IntOp::Cmp { op, signed }, Ty::BOOL, &[a, b])
    }

    /// `x != 0` as an unpushed op (an SCC or flag result).
    pub fn nonzero(&mut self, ty: Ty, x: ValueId) -> Op {
        let zero = self.konst(ty, 0);
        Op::Int(
            IntOp::Cmp {
                op: CmpOp::Lg,
                signed: false,
                },
            Args::new(&[x, zero]),
        )
    }

    pub fn b2u(&mut self, b: ValueId) -> ValueId {
        let (one, zero) = (self.konst(Ty::U32, 1), self.konst(Ty::U32, 0));
        self.select(Ty::U32, b, one, zero)
    }

    /// Place a per-lane `Bool` into whichever mask role B owns.
    pub fn put_mask(&mut self, roles: &[Operand], b: ValueId) -> R<()> {
        let Some(def) = self.role(roles) else {
            return Ok(());
        };
        let ballot = self.mask(MaskOp::Ballot, Ty::Mask, &[b]);
        let exec = self.exec();
        let op = Op::Mask(MaskOp::And, Args::new(&[ballot, exec]));
        match def.class {
            DefClass::Mask => self.cx.fill(def.operand, Ty::Mask, op).map(drop),
            DefClass::Data if usize::from(def.dwords) * 32 == self.guest.lanes() as usize => {
                let m = self.push(Ty::Mask, op);
                let ty = self.guest_int();
                self.cx
                    .fill(def.operand, ty, Op::Mask(MaskOp::ToBits, Args::new(&[m])))
                    .map(drop)
            }
            _ => Err(self.refuse("a lane mask written to a non-mask register")),
        }
    }

    pub fn guest_int(&self) -> Ty {
        match self.guest {
            Width::W32 => Ty::U32,
            Width::W64 => Ty::U64,
        }
    }

    /// A source used as a lane mask (`v_cndmask`, carry-in).
    pub fn mask_src(&mut self, k: usize) -> R<ValueId> {
        let f = self.field(k)?;
        if is_reg(f) {
            return self.read(Operand::Src(k as u8), Ty::Mask);
        }
        let bits = constant(f, Enc::U64)
            .map_err(|e| self.refuse(e))?
            .ok_or_else(|| self.refuse("a special operand used as a lane mask"))?;
        Ok(self.konst(Ty::Mask, bits & all_lanes(self.guest)))
    }

    /// `LaneBit` of a mask source.
    pub fn lane_bit(&mut self, k: usize) -> R<ValueId> {
        let m = self.mask_src(k)?;
        Ok(self.mask(MaskOp::LaneBit, Ty::BOOL, &[m]))
    }
}
