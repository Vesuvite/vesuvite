use super::super::ir::{FxMap, FxSet, MaskOp};
use super::super::lift_io::AbiReg;
use super::admit::{DefSpec, Operand, Owner, Want};
use super::masks::{Cond, ModeLat as Lat, Upper};
use super::regions::{Kind, Layout};
use super::skeleton::PatchSite;

pub(super) type Av = u32;

/// Dword `dword` of abstract value `node`; masks span the guest mask width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Slot {
    pub(super) node: Av,
    pub(super) dword: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Var {
    S(u8),
    V(u16),
    Vcc,
    Exec,
    Scc,
    /// A restructuring flag, wave-uniform.
    Flag(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum ATy {
    Mask,
    Bool,
    Data(u8),
}

#[derive(Clone, Debug)]
pub(super) enum New {
    Def(usize),
    Expr(Expr),
    /// Definition `def` where the relative index equals `k`, else the old value.
    Routed { def: usize, index: Index, k: u16 },
}

/// A `v_movrel*` register index read from M0: all of it, or the `v_movrelsd_2_b32` source or destination field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum IndexPart {
    Whole,
    Src10,
    Dst10,
}

impl IndexPart {
    pub(super) fn of(self, m0: u32) -> u32 {
        match self {
            IndexPart::Whole => m0,
            IndexPart::Src10 => m0 & 0x3FF,
            IndexPart::Dst10 => (m0 >> 16) & 0x3FF,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Index {
    pub(super) m0: Slot,
    pub(super) part: IndexPart,
}

/// How a `v_movrel*` with a dynamic M0 reaches its registers: candidates from a base up to the program's VGPRs.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Relative {
    pub(super) src: Option<(Index, u16, u16)>,
    pub(super) dst: Option<(Index, u16, u16)>,
}

/// Register contents before materialization.
#[derive(Clone, Debug)]
pub(super) enum Node {
    EntryExec,
    Const(u64),
    Entry(AbiReg),
    Def {
        site: usize,
        def: usize,
    },
    /// `Select(LaneBit(exec), new, old)` for a lane-masked write.
    Masked {
        new: New,
        old: Vec<Slot>,
    },
    Phi {
        block: usize,
    },
    Local {
        expr: Expr,
    },
    Poison(&'static str),
    /// `s_getpc_b64`: the program counter at this byte offset.
    Pc(u32),
}

/// A pure A-built computation over register slots.
#[derive(Clone, Debug)]
pub(super) enum Expr {
    Read(Vec<Slot>, Want),
    Const(u64, ATy),
    FromBits(Box<Expr>),
    /// The candidate at the relative index, or zero past the last.
    Indexed(Index, Vec<Slot>),
}

/// An A fill of one of its own definitions.
#[derive(Clone, Debug)]
pub(super) enum AFill {
    Mask(MaskOp, Vec<Expr>),
    Any(usize),
    /// `Any` of a Wave32 guest's 64-bit EXEC op, or its upper dword, an `upper` function of S0's upper dword `hi`.
    AnyOr { mask: usize, upper: Upper, hi: Expr },
    CmpxExec(usize),
}

#[derive(Default)]
pub(super) struct PSite {
    pub(super) block: usize,
    pub(super) inst: usize,
    pub(super) exec: Option<Slot>,
    pub(super) mode: Option<Lat>,
    pub(super) defs: Vec<DefSpec>,
    pub(super) effects: Vec<Owner>,
    pub(super) uses: Vec<(Operand, Expr)>,
    pub(super) fills: Vec<(usize, AFill)>,
    pub(super) patch: Option<PatchSite>,
    pub(super) window: Option<usize>,
    pub(super) locals: Vec<Av>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Special {
    None,
    /// The `s_setpc_b64` of a resolved far jump: control only.
    FarJump,
    Fetch,
    PatchedExp(usize),
}

#[derive(Clone)]
pub(super) struct Window {
    pub(super) range: std::ops::Range<usize>,
    pub(super) site: PatchSite,
    pub(super) srcs: Vec<(Operand, Expr)>,
}

/// What a block's two-way terminator tests.
#[derive(Clone, Copy, Debug)]
pub(super) enum Branch {
    Guest(Cond),
    Flag(u32),
}

#[derive(Default, Clone)]
pub(super) struct PBlock {
    pub(super) exec_in: Option<Slot>,
    pub(super) exec_out: Option<Slot>,
    pub(super) cond: Option<(Branch, Option<Slot>)>,
}

/// Dense variable ids in `var_key` order: SGPRs, VGPRs below 256, VCC, EXEC, SCC, then the layout's flags.
#[derive(Clone, Copy, Default)]
pub(super) struct VarSpace {
    flags: u32,
}

impl VarSpace {
    const VGPR: usize = 256;
    const VCC: usize = 512;
    const EXEC: usize = 513;
    const SCC: usize = 514;
    const FLAG: usize = 515;

    pub(super) fn of(layout: &Layout) -> Self {
        let kinds = layout.blocks.iter().filter_map(|b| match b.kind {
            Kind::Dispatch(f) => Some(f),
            _ => None,
        });
        let sets = layout.sets.iter().flatten().map(|&(f, _)| f);
        let flags = kinds.chain(sets).map(|f| f.saturating_add(1)).max().unwrap_or(0);
        // Cap dense flags at 61 so `VarSets` stays within 9 u64 words/block even on 40K-block dispatch CFGs.
        Self { flags: flags.min(61) }
    }

    pub(super) fn len(self) -> usize {
        Self::FLAG + self.flags as usize
    }

    pub(super) fn dense(self, var: Var) -> Option<usize> {
        Some(match var {
            Var::S(r) => usize::from(r),
            Var::V(r) if usize::from(r) < Self::VGPR => Self::VGPR + usize::from(r),
            Var::V(_) => return None,
            Var::Vcc => Self::VCC,
            Var::Exec => Self::EXEC,
            Var::Scc => Self::SCC,
            Var::Flag(f) if f < self.flags => Self::FLAG + f as usize,
            Var::Flag(_) => return None,
        })
    }

    pub(super) fn var(self, id: usize) -> Var {
        match id {
            0..Self::VGPR => Var::S(id as u8),
            Self::VGPR..Self::VCC => Var::V((id - Self::VGPR) as u16),
            Self::VCC => Var::Vcc,
            Self::EXEC => Var::Exec,
            Self::SCC => Var::Scc,
            _ => Var::Flag((id - Self::FLAG) as u32),
        }
    }
}

/// One bit per block and dense variable; variables outside the dense space go to `extra`.
#[derive(Default)]
pub(super) struct VarSets {
    words: usize,
    bits: Vec<u64>,
    extra: FxSet<(usize, Var)>,
}

impl VarSets {
    pub(super) fn new(space: VarSpace, blocks: usize) -> Self {
        let words = space.len().div_ceil(64);
        Self {
            words,
            bits: vec![0; words * blocks],
            extra: FxSet::default(),
        }
    }

    pub(super) fn insert(&mut self, space: VarSpace, b: usize, var: Var) {
        match space.dense(var) {
            Some(id) => self.bits[b * self.words + id / 64] |= 1 << (id % 64),
            None => {
                self.extra.insert((b, var));
            }
        }
    }

    pub(super) fn contains(&self, space: VarSpace, b: usize, var: Var) -> bool {
        match space.dense(var) {
            Some(id) => self.bits[b * self.words + id / 64] & (1 << (id % 64)) != 0,
            None => self.extra.contains(&(b, var)),
        }
    }

    /// Each block's dense ids, ascending, then the extra variables in no particular order.
    pub(super) fn each(&self, blocks: usize, mut f: impl FnMut(usize, Result<usize, Var>)) {
        for b in 0..blocks {
            for (w, &word) in self.bits[b * self.words..(b + 1) * self.words].iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    f(b, Ok(w * 64 + bits.trailing_zeros() as usize));
                    bits &= bits - 1;
                }
            }
        }
        for &(b, var) in &self.extra {
            f(b, Err(var));
        }
    }
}

/// What the survey pass saw each block do to registers, as supersets of the placed pass.
#[derive(Default)]
pub(super) struct Survey {
    pub(super) space: VarSpace,
    /// Variables read before any write in the block.
    pub(super) ue: VarSets,
    pub(super) defs: VarSets,
}

impl Survey {
    pub(super) fn new(space: VarSpace, blocks: usize) -> Self {
        Self {
            space,
            ue: VarSets::new(space, blocks),
            defs: VarSets::new(space, blocks),
        }
    }

    pub(super) fn reads(&self, b: usize, var: Var) -> bool {
        self.ue.contains(self.space, b, var)
    }

    pub(super) fn writes(&self, b: usize, var: Var) -> bool {
        self.defs.contains(self.space, b, var)
    }
}

/// Each block's current register values: active block in a dense array, finished blocks' writes in immutable sorted rows, plus O(1) dominator memo.
#[derive(Default)]
pub(super) struct Cur {
    space: VarSpace,
    extra: FxMap<Var, u32>,
    keep: bool,
    pub(super) active: usize,
    stamp: u32,
    stamps: Vec<u32>,
    written_stamps: Vec<u32>,
    live: Vec<Slot>,
    written: Vec<u32>,
    rows: Vec<Vec<(u32, Slot)>>,
    pub(super) memo: FxMap<(usize, u32), Slot>,
}

impl Cur {
    pub(super) fn new(space: VarSpace, blocks: usize, keep: bool) -> Self {
        let n = space.len();
        Self {
            space,
            extra: FxMap::default(),
            keep,
            active: usize::MAX,
            stamp: 0,
            stamps: vec![0; n],
            written_stamps: if keep { vec![0; n] } else { Vec::new() },
            live: vec![Slot { node: 0, dword: 0 }; n],
            written: Vec::new(),
            rows: if keep { vec![Vec::new(); blocks] } else { Vec::new() },
            memo: FxMap::default(),
        }
    }

    pub(super) fn find(&self, var: Var) -> Option<u32> {
        match self.space.dense(var) {
            Some(id) => Some(id as u32),
            None => self.extra.get(&var).copied(),
        }
    }

    pub(super) fn id(&mut self, var: Var) -> u32 {
        if let Some(id) = self.find(var) {
            return id;
        }
        let id = (self.space.len() + self.extra.len()) as u32;
        self.extra.insert(var, id);
        self.stamps.push(0);
        if self.keep {
            self.written_stamps.push(0);
        }
        self.live.push(Slot { node: 0, dword: 0 });
        id
    }

    #[inline]
    pub(super) fn put_read(&mut self, id: u32, s: Slot) {
        let k = id as usize;
        self.stamps[k] = self.stamp;
        self.live[k] = s;
    }

    #[inline]
    pub(super) fn put_write(&mut self, id: u32, s: Slot) {
        let k = id as usize;
        self.stamps[k] = self.stamp;
        self.live[k] = s;
        if self.keep && self.written_stamps[k] != self.stamp {
            self.written_stamps[k] = self.stamp;
            self.written.push(id);
        }
    }

    pub(super) fn enter(&mut self, b: usize) {
        self.stamp += 1;
        self.active = b;
        self.written.clear();
    }

    pub(super) fn leave(&mut self) {
        let b = std::mem::replace(&mut self.active, usize::MAX);
        if !self.keep || self.written.is_empty() {
            return;
        }
        self.written.sort_unstable();
        let row = &mut self.rows[b];
        row.reserve_exact(self.written.len());
        row.extend(self.written.iter().map(|&id| (id, self.live[id as usize])));
    }

    #[inline]
    pub(super) fn get_active(&self, var: Var) -> Option<Slot> {
        let id = self.find(var)?;
        (self.stamps[id as usize] == self.stamp).then(|| self.live[id as usize])
    }

    #[inline]
    pub(super) fn get_written_id(&self, b: usize, id: u32) -> Option<Slot> {
        let row = &self.rows[b];
        row.binary_search_by_key(&id, |&(k, _)| k).ok().map(|k| row[k].1)
    }
}

pub(super) struct Placement {
    pub(super) idom: Vec<Option<usize>>,
    pub(super) phi_at: FxMap<(usize, Var), Av>,
    /// Phis still without arms: node, block, variable, arms a dispatch edge makes dead.
    pub(super) placed: Vec<(Av, usize, Var, Vec<bool>)>,
    pub(super) seen: Survey,
    pub(super) done: Vec<bool>,
    /// The first block whose reads or writes the survey did not predict.
    pub(super) miss: Option<usize>,
}

pub(super) enum Ssa {
    Survey(Survey),
    Placed(Placement),
}

pub(super) struct EntryNodes {
    dense: Vec<Av>,
    extra: FxMap<Var, Av>,
}

impl EntryNodes {
    const NONE: Av = u32::MAX;
    const LEN: usize = 515;

    pub(super) fn new() -> Self {
        Self {
            dense: vec![Self::NONE; Self::LEN],
            extra: FxMap::default(),
        }
    }

    pub(super) fn clear(&mut self) {
        self.dense.fill(Self::NONE);
        self.extra.clear();
    }

    #[inline]
    fn slot(var: Var) -> Option<usize> {
        Some(match var {
            Var::S(r) => usize::from(r),
            Var::V(r) if r < 256 => 256 + usize::from(r),
            Var::V(_) => return None,
            Var::Vcc => 512,
            Var::Exec => 513,
            Var::Scc | Var::Flag(_) => 514,
        })
    }

    #[inline]
    pub(super) fn get(&self, var: Var) -> Option<Av> {
        match Self::slot(var) {
            Some(i) => {
                let v = self.dense[i];
                (v != Self::NONE).then_some(v)
            }
            None => self.extra.get(&var).copied(),
        }
    }

    #[inline]
    pub(super) fn insert(&mut self, var: Var, av: Av) {
        match Self::slot(var) {
            Some(i) => self.dense[i] = av,
            None => {
                self.extra.insert(var, av);
            }
        }
    }
}

pub(super) fn var_key(v: Var) -> (u8, u32) {
    match v {
        Var::S(r) => (0, u32::from(r)),
        Var::V(r) => (1, u32::from(r)),
        Var::Vcc => (2, 0),
        Var::Exec => (3, 0),
        Var::Scc => (4, 0),
        Var::Flag(f) => (5, f),
    }
}
