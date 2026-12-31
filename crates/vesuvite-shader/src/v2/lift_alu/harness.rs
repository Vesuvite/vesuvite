//! Real instruction words by mnemonic, lifted through a one-site skeleton and sealed.
use super::super::cfg::{Block, BlockId, StructuredNode, Terminator};
use super::super::contracts::V2Error;
use super::super::ir::{
    Args, ExecMask, FpMode, Input, Interface, MaskOp, Module, Op, Ty, Value, ValueId, Width,
};
use super::super::lift_cfg::{
    DefClass, DefSpec, Implicit, ModeState, Operand, Owner, SiteSpec, Skeleton, Use,
};
use crate::HwStage;
use crate::gfx10::{self, Encoding, Fields, Operand as Field};

pub const fn v(n: u16) -> u16 {
    256 + n
}
pub const LIT: u16 = 255;
pub const DST: Operand = Operand::Dst(0);
pub const SCC_DEF: Operand = Operand::Implicit(Implicit::Scc);
const ENDPGM: u32 = 0xBF81_0000;

#[derive(Clone, Debug)]
pub struct Asm {
    pub enc: Encoding,
    pub name: &'static str,
    pub dst: u16,
    pub sdst: u16,
    pub src: [u16; 3],
    pub abs: u8,
    pub neg: u8,
    pub neg_hi: u8,
    pub opsel: u8,
    pub opsel_hi: u8,
    pub clamp: bool,
    pub omod: u8,
    pub simm: u16,
    pub lit: u32,
    /// SDWA (0xF9), DPP16 (0xFA) or DPP8 (0xE9/0xEA) src0 code and its extra dword.
    pub ext: Option<(u16, u32)>,
}

impl Asm {
    pub fn new(enc: Encoding, name: &'static str) -> Self {
        let salu = matches!(
            enc,
            Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopc | Encoding::Sopk
        );
        Self {
            enc,
            name,
            dst: if salu { 0 } else { 0 },
            sdst: 106,
            src: if salu { [1, 2, 3] } else { [v(1), v(2), v(3)] },
            abs: 0,
            neg: 0,
            neg_hi: 0,
            opsel: 0,
            opsel_hi: 0b111,
            clamp: false,
            omod: 0,
            simm: 0,
            lit: 0,
            ext: None,
        }
    }
    pub fn src(mut self, k: usize, code: u16) -> Self {
        self.src[k] = code;
        self
    }
    pub fn lit(mut self, k: usize, x: u32) -> Self {
        self.src[k] = LIT;
        self.lit = x;
        self
    }
    pub fn with(mut self, f: impl FnOnce(&mut Self)) -> Self {
        f(&mut self);
        self
    }
    /// SDWA: `(dst_sel, dst_unused, [src0_sel, src1_sel], sext bits)`.
    pub fn sdwa(mut self, dst_sel: u32, unused: u32, sel: [u32; 2], sext: u32) -> Self {
        let reg = u32::from(self.src[0].saturating_sub(256) & 0xFF);
        let s0 = u32::from(self.src[0] < 256);
        let ext = reg
            | dst_sel << 8
            | unused << 11
            | u32::from(self.clamp) << 13
            | u32::from(self.omod) << 14
            | sel[0] << 16
            | (sext & 1) << 19
            | u32::from(self.neg & 1) << 20
            | u32::from(self.abs & 1) << 21
            | s0 << 23
            | sel[1] << 24
            | (sext >> 1 & 1) << 27
            | u32::from(self.neg >> 1 & 1) << 28
            | u32::from(self.abs >> 1 & 1) << 29;
        self.ext = Some((0xF9, ext));
        self
    }
    pub fn dpp16(mut self, ctrl: u32, row_mask: u32, bank_mask: u32, bc: bool, fi: bool) -> Self {
        let reg = u32::from(self.src[0] - 256);
        let ext = reg
            | ctrl << 8
            | u32::from(fi) << 18
            | u32::from(bc) << 19
            | bank_mask << 24
            | row_mask << 28;
        self.ext = Some((0xFA, ext));
        self
    }
    pub fn dpp8(mut self, sel: [u32; 8], fi: bool) -> Self {
        let reg = u32::from(self.src[0] - 256);
        let sel = sel.iter().enumerate().fold(0, |a, (i, s)| a | s << (3 * i));
        self.ext = Some((if fi { 0xEA } else { 0xE9 }, reg | sel << 8));
        self
    }

    fn encode(&self, op: u32) -> Vec<u32> {
        let s = self.src.map(u32::from);
        let d = u32::from(self.dst);
        let src0 = self.ext.map_or(s[0], |(c, _)| u32::from(c));
        let mut w = match self.enc {
            Encoding::Sop2 => vec![0x8000_0000 | op << 23 | d << 16 | (s[1] & 0xFF) << 8 | s[0] & 0xFF],
            Encoding::Sop1 => vec![0xBE80_0000 | d << 16 | op << 8 | s[0] & 0xFF],
            Encoding::Sopc => vec![0xBF00_0000 | op << 16 | (s[1] & 0xFF) << 8 | s[0] & 0xFF],
            Encoding::Sopk => vec![0xB000_0000 | op << 23 | d << 16 | u32::from(self.simm)],
            Encoding::Vop1 => vec![0x7E00_0000 | d << 17 | op << 9 | src0],
            Encoding::Vop2 => vec![op << 25 | d << 17 | (s[1] & 0xFF) << 9 | src0],
            Encoding::Vopc => vec![0x7C00_0000 | op << 17 | (s[1] & 0xFF) << 9 | src0],
            Encoding::Vop3 => {
                let probe = gfx10::Instruction {
                    offset: 0,
                    encoding: Encoding::Vop3,
                    opcode: op as u16,
                    words: vec![],
                };
                let mid = if probe.name().is_some_and(|n| VOP3B.contains(&n)) {
                    u32::from(self.sdst & 0x7F) << 8
                } else {
                    u32::from(self.opsel) << 11 | u32::from(self.abs) << 8
                };
                vec![
                    0xD400_0000 | op << 16 | u32::from(self.clamp) << 15 | mid | d & 0xFF,
                    u32::from(self.neg) << 29
                        | u32::from(self.omod) << 27
                        | s[2] << 18
                        | s[1] << 9
                        | s[0],
                ]
            }
            Encoding::Vop3p => vec![
                0xCC00_0000
                    | op << 16
                    | u32::from(self.clamp) << 15
                    | u32::from(self.opsel_hi >> 2 & 1) << 14
                    | u32::from(self.opsel) << 11
                    | u32::from(self.neg_hi) << 8
                    | d & 0xFF,
                u32::from(self.neg) << 29
                    | u32::from(self.opsel_hi & 3) << 27
                    | s[2] << 18
                    | s[1] << 9
                    | s[0],
            ],
            _ => unreachable!("not an ALU encoding"),
        };
        if let Some((_, ext)) = self.ext {
            w.push(ext);
        } else if s.contains(&u32::from(LIT))
            || self.name.contains("mk_")
            || self.name.contains("ak_")
            || self.name == "s_setreg_imm32_b32"
        {
            w.push(self.lit);
        }
        w
    }

    pub fn words(&self) -> Vec<u32> {
        let limit = match self.enc {
            Encoding::Vop3 => 0x400,
            _ => 0x100,
        };
        let op = (0..limit)
            .find(|&op| decode(&self.encode(op)).is_some_and(|i| i.name() == Some(self.name)))
            .unwrap_or_else(|| panic!("no {:?} opcode named {}", self.enc, self.name));
        self.encode(op)
    }

    pub fn site(&self) -> Site {
        Site::new(self.words(), Width::W64)
    }
}

const VOP3B: [&str; 10] = [
    "v_add_co_u32",
    "v_sub_co_u32",
    "v_subrev_co_u32",
    "v_add_co_ci_u32",
    "v_sub_co_ci_u32",
    "v_subrev_co_ci_u32",
    "v_div_scale_f32",
    "v_div_scale_f64",
    "v_mad_u64_u32",
    "v_mad_i64_i32",
];

fn decode(words: &[u32]) -> Option<gfx10::Instruction> {
    let bytes: Vec<u8> = words
        .iter()
        .chain(&[0, ENDPGM])
        .flat_map(|w| w.to_le_bytes())
        .collect();
    gfx10::decode(&bytes).ok()?.into_iter().next()
}

fn width_of(f: Field) -> u8 {
    match f {
        Field::Scalar { dwords, .. } | Field::Vector { dwords, .. } => dwords,
        _ => 1,
    }
}

fn data_ty(dwords: u8) -> Ty {
    if dwords == 2 { Ty::U64 } else { Ty::U32 }
}

pub struct Site {
    pub inst: gfx10::Instruction,
    pub guest: Width,
    pub mode: ModeState,
    pub stage: HwStage,
    pub uses: Vec<(Operand, Ty)>,
    pub defs: Vec<DefSpec>,
}

impl Site {
    pub fn new(words: Vec<u32>, guest: Width) -> Self {
        let inst = decode(&words).expect("decodable");
        assert_eq!(inst.words, words, "the whole instruction decodes");
        let mut s = Self {
            inst,
            guest,
            mode: ModeState::CONSOLE_ENTRY,
            stage: HwStage::Cs,
            uses: Vec::new(),
            defs: Vec::new(),
        };
        s.derive();
        s
    }

    pub fn fields(&self) -> Fields {
        self.inst.fields(self.guest == Width::W64)
    }

    fn derive(&mut self) {
        let fields = self.fields();
        let name = self.inst.name().unwrap_or("");
        self.uses.clear();
        self.defs.clear();
        let (dst, src, carry) = match &fields {
            Fields::Valu(v) => (v.dst, v.src.clone(), v.carry),
            Fields::Sop { dst, src, .. } => (*dst, src.clone(), None),
            _ => (None, vec![], None),
        };
        for (k, f) in src.iter().enumerate() {
            let reg = matches!(f, Field::Vector { .. })
                || matches!(f, Field::Scalar { code, .. } if *code != gfx10::NULL);
            if reg {
                self.uses.push((Operand::Src(k as u8), data_ty(width_of(*f))));
            }
        }
        let dst_dwords = dst.map_or(1, width_of);
        self.uses.push((DST, data_ty(dst_dwords)));
        self.uses.push((SCC_DEF, Ty::BOOL));
        self.uses.push((Operand::Implicit(Implicit::Vcc), Ty::Mask));
        self.uses.push((Operand::Implicit(Implicit::LdsDirect), Ty::U32));
        let compare = matches!(self.inst.encoding, Encoding::Vopc)
            || self.inst.encoding == Encoding::Vop3 && self.inst.opcode < 0x100;
        if name.starts_with("v_cmpx") {
            self.def(Operand::Implicit(Implicit::CmpResult), Owner::B, DefClass::Mask, 1);
            self.def(Operand::Implicit(Implicit::Exec), Owner::A, DefClass::Mask, 1);
        } else if compare {
            self.def(DST, Owner::B, DefClass::Mask, 1);
        } else if dst.is_some_and(|d| !matches!(d, Field::Scalar { code: gfx10::NULL, .. })) {
            self.def(DST, Owner::B, DefClass::Data, dst_dwords);
        }
        if carry.is_some() {
            self.def(Operand::Carry, Owner::B, DefClass::Mask, 1);
        }
    }

    pub fn wave(mut self, guest: Width) -> Self {
        self.guest = guest;
        self.derive();
        self
    }
    pub fn mode(mut self, mode: ModeState) -> Self {
        self.mode = mode;
        self
    }
    pub fn use_ty(mut self, o: Operand, ty: Ty) -> Self {
        self.uses.retain(|(u, _)| *u != o);
        self.uses.push((o, ty));
        self
    }
    pub fn def(&mut self, operand: Operand, owner: Owner, class: DefClass, dwords: u8) {
        self.defs.retain(|d| d.operand != operand);
        self.defs.push(DefSpec {
            operand,
            owner,
            dwords,
            class,
            lane_masked: false,
        });
    }
    pub fn with_def(mut self, o: Operand, owner: Owner, class: DefClass, dwords: u8) -> Self {
        self.def(o, owner, class, dwords);
        self
    }
    pub fn scc(self) -> Self {
        self.with_def(SCC_DEF, Owner::B, DefClass::Scc, 1)
    }

    /// Run B on the site, fill A's slots with placeholders, then seal and verify.
    pub fn lift(&self) -> Result<Lifted, V2Error> {
        let value = |ty, op| Value {
            offset: 0,
            ty,
            op,
            guard: None,
        };
        let mut values = vec![value(Ty::Mask, Op::EntryExec)];
        let mut uses = Vec::new();
        for (i, &(operand, ty)) in self.uses.iter().enumerate() {
            let op = match ty {
                Ty::Mask => Op::Mask(MaskOp::Launch, Args::new(&[])),
                _ => Op::Input(Input::UserSgpr(i as u8)),
            };
            uses.push(Use {
                operand,
                value: ValueId(values.len() as u32),
            });
            values.push(value(ty, op));
        }
        let exec = ExecMask(ValueId(0));
        let module = Module {
            stage: self.stage,
            guest: self.guest,
            entry: BlockId(0),
            blocks: vec![Block::new(
                exec,
                (0..values.len() as u32).map(ValueId).collect(),
                Terminator::Return,
            )],
            values,
            regions: vec![StructuredNode::Return(BlockId(0))],
            workgroup_size: Some([64, 1, 1]),
            lds_bytes: 0,
            private_words: 0,
            code_consts: None,
            interface: Interface::default(),
        };
        let fields = self.fields();
        let mut s = Skeleton::new(module, vec![(self.inst.clone(), fields)]);
        let site = s.add_site(SiteSpec {
            block: BlockId(0),
            inst: 0,
            exec,
            mode: self.mode,
            uses,
            defs: &self.defs,
            effects: &[],
            after: None,
        })?;
        let defs: Vec<(Operand, ValueId)> = s
            .site(site)
            .expect("site")
            .defs
            .iter()
            .map(|d| (d.operand, d.value))
            .collect();
        let mut s = super::lift_skeleton(s)?;
        for d in self.defs.iter().filter(|d| d.owner == Owner::A) {
            let ty = if d.class == DefClass::Mask { Ty::Mask } else { Ty::U32 };
            let op = match ty {
                Ty::Mask => Op::Mask(MaskOp::Launch, Args::new(&[])),
                _ => Op::Bits(0),
            };
            s.cx(site, Owner::A).fill(d.operand, ty, op)?;
        }
        let m = s.seal()?;
        Ok(Lifted { m, defs })
    }
}

pub struct Lifted {
    pub m: Module,
    pub defs: Vec<(Operand, ValueId)>,
}

impl Lifted {
    pub fn def(&self, o: Operand) -> ValueId {
        self.defs
            .iter()
            .find(|(d, _)| *d == o)
            .map(|(_, v)| *v)
            .unwrap_or_else(|| panic!("no definition {o:?}"))
    }
    pub fn op(&self, v: ValueId) -> &Op {
        &self.m.values[v.index()].op
    }
    pub fn ty(&self, v: ValueId) -> Ty {
        self.m.values[v.index()].ty
    }
    pub fn dst(&self) -> &Op {
        self.op(self.def(DST))
    }
    pub fn bits(&self, v: ValueId) -> Option<u64> {
        match self.op(v) {
            Op::Bits(b) => Some(*b),
            Op::Bitcast(x) => self.bits(*x),
            _ => None,
        }
    }
    /// Look through same-width bitcasts to the producing value.
    pub fn source(&self, v: ValueId) -> ValueId {
        match self.op(v) {
            Op::Bitcast(x) => self.source(*x),
            _ => v,
        }
    }
    pub fn input(&self, v: ValueId) -> Option<u8> {
        match self.op(self.source(v)) {
            Op::Input(Input::UserSgpr(i)) => Some(*i),
            _ => None,
        }
    }
    /// Every FP and conversion op with its mode, in value order.
    pub fn modes(&self) -> Vec<(ValueId, FpMode)> {
        self.m
            .values
            .iter()
            .enumerate()
            .filter_map(|(i, v)| match v.op {
                Op::Fp(_, _, m) | Op::Cvt(_, _, m) => Some((ValueId(i as u32), m)),
                _ => None,
            })
            .collect()
    }
    pub fn count(&self, f: impl Fn(&Op) -> bool) -> usize {
        self.m.values.iter().filter(|v| f(&v.op)).count()
    }
    /// All values past the pre-placed inputs, as `(type, op)` for cross-site comparison.
    pub fn body(&self) -> Vec<(Ty, Op)> {
        let first = self.defs.iter().map(|(_, v)| v.0).min().unwrap_or(0) as usize;
        self.m.values[first..]
            .iter()
            .map(|v| (v.ty, v.op.clone()))
            .collect()
    }
}
