use super::super::super::contracts::{Phase, V2Error, refuse};
use super::super::super::ir::{
    AccessRole, Address, Args, AtomicOp, CmpOp, CompType, CvtOp, EffectId, FxMap, FxSet, ImageOp, IntOp, LaneOp,
    MemAccess, MemOp, MemSpace, Module, Op, OriginKey, ResourceProvenance, Scalar, Ty, ValueId, ViewKey,
};
use super::code_addr::same_type_source;
use super::tracer::lane_mask;
use super::waterfall::merge_alternatives;
use crate::NativeProgram;

/// The single origin of a descriptor value after merging; alternatives keep typed dispatch.
pub(super) fn origin_key(m: &Module, d: ValueId) -> Option<OriginKey> {
    match &m.values[d.index()].op {
        Op::Descriptor(ResourceProvenance::Root { slot, .. }) => {
            Some(OriginKey::Root { slot: *slot })
        }
        Op::Descriptor(ResourceProvenance::Table { slot, .. }) => {
            Some(OriginKey::Table { slot: *slot })
        }
        Op::Descriptor(ResourceProvenance::Heap { .. }) => Some(OriginKey::Heap),
        Op::Descriptor(ResourceProvenance::ImmediateSampler(words)) => {
            Some(OriginKey::ImmediateSampler(*words))
        }
        _ => None,
    }
}

/// Numeric-class votes of a view's texel data: v1's strong use and def votes (`vote_uses.rs`), weak ones dropped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Votes {
    float: bool,
    sint: bool,
    uint: bool,
}

impl Votes {
    fn any(self) -> bool {
        self.float || self.sint || self.uint
    }

    fn merge(&mut self, other: Votes) {
        self.float |= other.float;
        self.sint |= other.sint;
        self.uint |= other.uint;
    }

    fn one(c: CompType) -> Votes {
        Votes {
            float: matches!(c, CompType::Float | CompType::Unorm | CompType::Snorm),
            sint: c == CompType::Sint,
            uint: c == CompType::Uint,
        }
    }

    /// v1's `resolve_strong` then `ty_or_f32`: float over sint over uint, and float without evidence.
    fn comp(self) -> CompType {
        if self.sint && !self.float {
            CompType::Sint
        } else if self.uint && !self.float {
            CompType::Uint
        } else {
            CompType::Float
        }
    }
}

/// The operands whose bits `op` passes on unchanged: reinterprets, (de)composes, phi or select arms, and lane moves.
fn for_each_copy_operand(op: &Op, mut f: impl FnMut(ValueId)) {
    match op {
        Op::Bitcast(x) | Op::Extract { value: x, .. } => f(*x),
        Op::Compose(parts) => parts.iter().copied().for_each(f),
        Op::Phi(arms) => arms.iter().for_each(|&(_, v)| f(v)),
        Op::Select { yes, no, .. } => {
            f(*yes);
            f(*no);
        }
        Op::Lane(op, a) => {
            let a = a.as_slice();
            match op {
                LaneOp::Write => {
                    f(a[0]);
                    f(a[2]);
                }
                LaneOp::Dpp { .. } => {
                    f(a[0]);
                    f(a[1]);
                }
                LaneOp::Bpermute | LaneOp::Permute => f(a[1]),
                LaneOp::ReadFirst | LaneOp::Read | LaneOp::Swizzle(_) | LaneOp::Permlane16 { .. } => f(a[0]),
            }
        }
        _ => {}
    }
}

/// Whether `op` passes the bits of `x` on unchanged.
fn is_copy_operand(op: &Op, x: ValueId) -> bool {
    let mut hit = false;
    for_each_copy_operand(op, |s| hit |= s == x);
    hit
}

/// v1's `is_float_sign_mask_op`: an `and`/`xor`/`or` with a sign, magnitude or exponent mask is only a weak float vote.
fn sign_mask(m: &Module, args: &Args) -> bool {
    let mask = |v: &ValueId| matches!(m.values[v.index()].op, Op::Bits(0x7fff_ffff | 0x8000_0000 | 0x7f80_0000));
    args.as_slice().iter().any(mask)
}

/// The numeric class an integer op gives its operands and result: signed ops vote `Sint`, the rest `Uint`.
fn int_vote(m: &Module, op: IntOp, args: &Args) -> Option<CompType> {
    use IntOp as I;
    Some(match op {
        I::And | I::Or | I::Xor if sign_mask(m, args) => return None,
        I::Ashr | I::SignExtend { .. } => CompType::Sint,
        I::Cmp { op, signed } => match (op, signed) {
            (CmpOp::Eq | CmpOp::Neq | CmpOp::Lg, _) | (_, false) => CompType::Uint,
            _ => CompType::Sint,
        },
        I::AddSat { signed }
        | I::SubSat { signed }
        | I::MulHi { signed }
        | I::Mul24 { signed }
        | I::MulHi24 { signed }
        | I::Mad24 { signed }
        | I::Mad64 { signed }
        | I::Min { signed }
        | I::Max { signed }
        | I::Min3 { signed }
        | I::Max3 { signed }
        | I::Med3 { signed }
        | I::Bfe { signed }
        | I::FindMsb { signed }
        | I::Dot { signed, .. } => {
            if signed {
                CompType::Sint
            } else {
                CompType::Uint
            }
        }
        _ => CompType::Uint,
    })
}

/// The vote of `user` reading the bits of `x` (v1's `classify_use_inst`); `None` for a copy or a weak use.
fn use_vote(m: &Module, user: &Op, x: ValueId) -> Option<CompType> {
    match user {
        Op::Fp(..) => Some(CompType::Float),
        Op::Cvt(op, ..) => Some(match op {
            CvtOp::FromInt { signed: true } | CvtOp::FromNorm { signed: true, .. } | CvtOp::PackInt { signed: true } => CompType::Sint,
            CvtOp::FromInt { signed: false } | CvtOp::FromNorm { signed: false, .. } | CvtOp::FromByte(_) | CvtOp::FromHalfBits | CvtOp::PackInt { signed: false } => {
                CompType::Uint
            }
            _ => CompType::Float,
        }),
        Op::Int(op, args) => int_vote(m, *op, args),
        Op::Mem(a) if a.data.as_slice().contains(&x) => None,
        Op::Mem(a) => Some(match (a.op, &a.address) {
            (MemOp::Image(ImageOp::Sample { .. } | ImageOp::Gather4 { .. }), Address::Image { coords, .. })
                if coords.contains(&x) =>
            {
                CompType::Float
            }
            _ => CompType::Uint,
        }),
        _ => None,
    }
}

/// The vote of the op that produced `v` (v1's `classify_def_inst` and `classify_const_operand`).
fn def_vote(m: &Module, v: ValueId) -> Option<CompType> {
    let value = &m.values[v.index()];
    match &value.op {
        Op::Fp(..) => Some(CompType::Float),
        Op::Cvt(op, ..) => Some(match op {
            CvtOp::ToInt { signed: true, .. } | CvtOp::PackInt { signed: true } => CompType::Sint,
            CvtOp::ToInt { signed: false, .. } | CvtOp::PackInt { signed: false } => CompType::Uint,
            _ => CompType::Float,
        }),
        Op::Int(op, args) => int_vote(m, *op, args),
        Op::Bits(_) if value.ty.scalar().is_some_and(Scalar::is_float) => Some(CompType::Float),
        // A literal with no exponent bits is an integer; a float-looking one is a weak vote.
        &Op::Bits(b) if b != 0 && b & 0x7f80_0000 == 0 => Some(CompType::Uint),
        _ => None,
    }
}

enum SmallSeen {
    Inline { buf: [ValueId; 32], len: u8 },
    Set(FxSet<ValueId>),
}

impl SmallSeen {
    fn new(init: &[ValueId]) -> Self {
        let mut s = Self::Inline {
            buf: [ValueId(0); 32],
            len: 0,
        };
        for &x in init {
            s.insert(x);
        }
        s
    }

    fn insert(&mut self, x: ValueId) -> bool {
        match self {
            Self::Inline { buf, len } => {
                let n = usize::from(*len);
                if buf[..n].contains(&x) {
                    return false;
                }
                if n < buf.len() {
                    buf[n] = x;
                    *len += 1;
                    return true;
                }
                let mut set: FxSet<ValueId> = buf.iter().copied().collect();
                let added = set.insert(x);
                *self = Self::Set(set);
                added
            }
            Self::Set(s) => s.insert(x),
        }
    }
}

/// v1's `uses_votes_scan`: the votes of the readers of `roots` through copies, those past a phi only without a
/// direct one. A write merge's kept arm reaches only skipped lanes, so it is no use.
fn use_votes(m: &Module, flow: &DataFlow, roots: &[ValueId]) -> Votes {
    let mut seen = SmallSeen::new(roots);
    let mut direct = Votes::default();
    let mut past_phi = Vec::new();
    let mut work = roots.to_vec();
    let mut scan = |work: &mut Vec<ValueId>, votes: &mut Votes, past_phi: &mut Vec<ValueId>, through_phi: bool| {
        while let Some(x) = work.pop() {
            for &u in flow.users(x) {
                let user = &m.values[u.index()].op;
                if !is_copy_operand(user, x) {
                    if let Some(c) = use_vote(m, user, x) {
                        votes.merge(Votes::one(c));
                    }
                } else if !flow.write_keeps(m, u, x) && seen.insert(u) {
                    match user {
                        Op::Phi(_) if !through_phi => past_phi.push(u),
                        _ => work.push(u),
                    }
                }
            }
        }
    };
    scan(&mut work, &mut direct, &mut past_phi, false);
    if direct.any() || past_phi.is_empty() {
        return direct;
    }
    let mut phi = Votes::default();
    scan(&mut past_phi, &mut phi, &mut Vec::new(), true);
    phi.merge(direct);
    phi
}

/// The values `data` copies, through copies: the leaves whose op makes new bits.
fn copied_leaves(m: &Module, data: &[ValueId]) -> Vec<ValueId> {
    let mut seen = SmallSeen::new(data);
    let mut work = data.to_vec();
    let mut leaves = Vec::new();
    while let Some(x) = work.pop() {
        let mut copies = false;
        for_each_copy_operand(&m.values[x.index()].op, |s| {
            copies = true;
            if seen.insert(s) {
                work.push(s);
            }
        });
        if !copies {
            leaves.push(x);
        }
    }
    leaves
}

fn def_votes_of(m: &Module, leaves: &[ValueId]) -> Votes {
    let mut defs = Votes::default();
    for &x in leaves {
        if let Some(c) = def_vote(m, x) {
            defs.merge(Votes::one(c));
        }
    }
    defs
}

/// v1's `infer_values_from_defs_votes`: the votes of the producers of `data` through copies.
fn def_votes(m: &Module, data: &[ValueId]) -> Votes {
    def_votes_of(m, &copied_leaves(m, data))
}

/// v1's `def_reaches_untyped_ds_read`: `leaves` contains a full-dword LDS load's bits.
fn copies_lds_read_of(m: &Module, leaves: &[ValueId]) -> bool {
    leaves.iter().any(|&x| {
        let Op::Loaded(EffectId(e)) = m.values[x.index()].op else { return false };
        matches!(&m.values[e.index()].op, Op::Mem(a) if a.op == MemOp::Load
            && matches!(a.space, MemSpace::Lds | MemSpace::Gds)
            && !a.flags.byte
            && a.result.and_then(Ty::scalar) == Some(Scalar::U32))
    })
}

/// v1's `lds_store_votes_scan`: the class every LDS write and atomic gives the shared memory it fills.
fn lds_votes(m: &Module, flow: &DataFlow) -> Votes {
    let mut votes = Votes::default();
    // Votes merge by union, so index order gives the same result as any other.
    for id in (0..flow.placed.len()).filter(|&i| flow.placed[i]).map(|i| ValueId(i as u32)) {
        let Op::Mem(a) = &m.values[id.index()].op else { continue };
        if !matches!(a.space, MemSpace::Lds | MemSpace::Gds) {
            continue;
        }
        let vote = match a.op {
            MemOp::Atomic { op: AtomicOp::Swap, .. } => continue,
            MemOp::Atomic { op: AtomicOp::SMin | AtomicOp::SMax, .. } => Votes::one(CompType::Sint),
            MemOp::Atomic { op: AtomicOp::FAdd | AtomicOp::FMin | AtomicOp::FMax | AtomicOp::FCmpSwap, .. } => {
                Votes::one(CompType::Float)
            }
            MemOp::Atomic { .. } => Votes::one(CompType::Uint),
            MemOp::Store if a.flags.byte || a.data.as_slice().iter().any(|d| m.values[d.index()].ty.scalar() == Some(Scalar::U16)) => {
                Votes::one(CompType::Uint)
            }
            MemOp::Store => def_votes(m, a.data.as_slice()),
            _ => continue,
        };
        votes.merge(vote);
    }
    votes
}

/// What an access's own op tells of its view: a fixed class, or dataflow votes its view group resolves together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Evidence {
    /// A format, a sample/gather/LOD query, a d16 image texel, an atomic or a BVH: never outvoted.
    Strong(CompType),
    /// Dataflow votes, and whether the access stores bits copied from an LDS read (v1's LDS fallback tier).
    Weak(Votes, bool),
}

fn strong_evidence(a: &MemAccess) -> Option<CompType> {
    if let Some(format) = a.format {
        return Some(format_comp(format).unwrap_or(CompType::Uint));
    }
    match a.op {
        MemOp::Atomic { op, .. } => Some(match op {
            AtomicOp::SMin | AtomicOp::SMax => CompType::Sint,
            AtomicOp::FAdd | AtomicOp::FMin | AtomicOp::FMax | AtomicOp::FCmpSwap => CompType::Float,
            _ => CompType::Uint,
        }),
        MemOp::Bvh => Some(CompType::Uint),
        MemOp::Image(ImageOp::Sample { .. } | ImageOp::Gather4 { .. } | ImageOp::GetLod) => Some(CompType::Float),
        _ if a.flags.d16 && a.space == MemSpace::Image => Some(CompType::Float),
        _ => None,
    }
}

fn access_evidence(m: &Module, flow: &DataFlow, effect: ValueId, a: &MemAccess) -> Evidence {
    if let Some(c) = strong_evidence(a) {
        return Evidence::Strong(c);
    }
    match a.op {
        MemOp::Image(ImageOp::Store { .. }) | MemOp::Store => {
            let data = a.data.as_slice();
            let leaves = copied_leaves(m, data);
            let defs = def_votes_of(m, &leaves);
            let votes = if defs.any() { defs } else { use_votes(m, flow, data) };
            Evidence::Weak(votes, copies_lds_read_of(m, &leaves))
        }
        MemOp::Image(ImageOp::Load { .. }) | MemOp::Load => Evidence::Weak(
            flow.loaded(effect).map_or_else(Votes::default, |l| use_votes(m, flow, &[l])),
            false,
        ),
        MemOp::Image(ImageOp::GetResinfo) => Evidence::Weak(Votes::default(), false),
        _ => unreachable!(),
    }
}

/// v1's fixed place of a texel access, the emitter's view group at a constant entry: its view origin and entry.
fn texel_place(m: &Module, a: &MemAccess) -> Option<(OriginKey, u64)> {
    if matches!(a.op, MemOp::Atomic { .. } | MemOp::Bvh) || !matches!(a.space, MemSpace::Image | MemSpace::Buffer) {
        return None;
    }
    let d = a.descriptor?;
    let Op::Descriptor(ResourceProvenance::Table { index, .. } | ResourceProvenance::Heap { index, .. }) =
        &m.values[d.index()].op
    else {
        return None;
    };
    let Op::Bits(entry) = m.values[index.index()].op else {
        return None;
    };
    Some((origin_key(m, d)?, entry))
}

/// Each access's view component type, as v1 votes a place: strong evidence keeps its own class, and the weak
/// accesses of a fixed place resolve together over every live member's votes, strong ones included. Without
/// any, a place storing bits copied from an LDS read takes the class of the program's LDS writes. A place still
/// without votes that an image store writes is `Uint`: a float view lets the driver narrow the stored bits.
#[cfg(test)]
pub(super) fn view_comps(m: &Module, flow: &DataFlow) -> FxMap<ValueId, CompType> {
    let mem_indices: Vec<usize> = m
        .values
        .iter()
        .enumerate()
        .filter_map(|(i, v)| matches!(&v.op, Op::Mem(a) if a.descriptor.is_some()).then_some(i))
        .collect();
    view_comps_for(m, flow, &mem_indices)
}

fn view_comps_for(m: &Module, flow: &DataFlow, mem_indices: &[usize]) -> FxMap<ValueId, CompType> {
    let mut out = FxMap::default();
    let mut pooled: FxMap<(OriginKey, u64), (Votes, bool, bool)> = FxMap::default();
    let mut weak = Vec::new();
    for &i in mem_indices {
        let Op::Mem(a) = &m.values[i].op else { continue };
        let id = ValueId(i as u32);
        let group = texel_place(m, a).filter(|_| flow.placed[i]);
        let (votes, lds) = match access_evidence(m, flow, id, a) {
            Evidence::Strong(c) => {
                out.insert(id, c);
                (Votes::one(c), false)
            }
            Evidence::Weak(votes, lds) => {
                weak.push((id, group, (votes, lds, image_store(a))));
                (votes, lds)
            }
        };
        if let Some(g) = group {
            let p = pooled.entry(g).or_default();
            p.0.merge(votes);
            p.1 |= lds;
            p.2 |= image_store(a);
        }
    }
    let mut shared = None;
    for (id, group, own) in weak {
        let (votes, lds, stored) = group.map_or(own, |g| pooled[&g]);
        let votes = if !votes.any() && lds { *shared.get_or_insert_with(|| lds_votes(m, flow)) } else { votes };
        out.insert(id, if !votes.any() && stored { CompType::Uint } else { votes.comp() });
    }
    out
}

pub(super) fn image_store(a: &MemAccess) -> bool {
    a.space == MemSpace::Image && matches!(a.op, MemOp::Image(ImageOp::Store { .. }))
}

pub(super) fn access_role(op: MemOp) -> AccessRole {
    match op {
        MemOp::Load | MemOp::Bvh | MemOp::Image(ImageOp::Load { .. }) => AccessRole::Read,
        MemOp::Store | MemOp::Image(ImageOp::Store { .. }) => AccessRole::Write,
        MemOp::Atomic { .. } => AccessRole::Atomic,
        MemOp::Image(ImageOp::Sample { .. } | ImageOp::Gather4 { .. }) => AccessRole::Sample,
        MemOp::Image(ImageOp::GetResinfo | ImageOp::GetLod) => AccessRole::Query,
    }
}

/// Component type of a GFX10 unified buffer format (Table 47 numbering).
pub(crate) fn format_comp(format: u8) -> Option<CompType> {
    super::super::buffer::unified_format(format).map(super::super::buffer::UnifiedFormat::comp)
}

/// Over the values placed in blocks (dead arena values read nothing): every value's users, each memory effect's
/// `Loaded` result, and every block's EXEC.
pub(super) struct DataFlow {
    /// Indexed by `ValueId`.
    placed: Vec<bool>,
    /// Readers of value `x`, in block order, are `users_val[users_off[x]..users_off[x + 1]]`.
    users_off: Vec<u32>,
    users_val: Vec<ValueId>,
    /// Indexed by effect; `NO_LOAD` for an effect without a placed `Loaded`.
    loaded: Vec<ValueId>,
    execs: FxSet<ValueId>,
}

const NO_LOAD: ValueId = ValueId(u32::MAX);

impl DataFlow {
    pub(super) fn of(m: &Module) -> Self {
        let n = m.values.len();
        let mut placed = vec![false; n];
        // Block order keeps each `users` list and `loaded` winner independent of hash order.
        let mut order = Vec::with_capacity(n);
        for b in &m.blocks {
            for &id in &b.instructions {
                if !std::mem::replace(&mut placed[id.index()], true) {
                    order.push(id);
                }
            }
        }
        let mut execs: FxSet<ValueId> = m.blocks.iter().map(|b| same_type_source(m, b.exec.0)).collect();
        let mut users_off = vec![0u32; n + 1];
        for &id in &order {
            let op = &m.values[id.index()].op;
            if let Op::Mem(a) = op {
                // An access's lanes are its site's EXEC, which outlives the block opt flattens or merges away.
                execs.insert(same_type_source(m, a.lanes.0));
            }
            op.for_each_operand(|o| {
                if let Some(c) = users_off.get_mut(o.index() + 1) {
                    *c += 1;
                }
            });
        }
        for i in 0..n {
            users_off[i + 1] += users_off[i];
        }
        let mut users_val = vec![NO_LOAD; users_off[n] as usize];
        let mut loaded = vec![NO_LOAD; n];
        for &id in &order {
            let op = &m.values[id.index()].op;
            op.for_each_operand(|o| {
                if o.index() < n {
                    let at = &mut users_off[o.index()];
                    users_val[*at as usize] = id;
                    *at += 1;
                }
            });
            if let Op::Loaded(EffectId(e)) = *op
                && let Some(l) = loaded.get_mut(e.index())
            {
                *l = id;
            }
        }
        users_off.copy_within(0..n, 1);
        users_off[0] = 0;
        DataFlow { placed, users_off, users_val, loaded, execs }
    }

    /// The placed readers of `x`, once per operand read, in block order.
    fn users(&self, x: ValueId) -> &[ValueId] {
        match (self.users_off.get(x.index()), self.users_off.get(x.index() + 1)) {
            (Some(&a), Some(&b)) => &self.users_val[a as usize..b as usize],
            _ => &[],
        }
    }

    /// The last placed `Loaded` of `effect`, in block order.
    fn loaded(&self, effect: ValueId) -> Option<ValueId> {
        self.loaded.get(effect.index()).copied().filter(|&l| l != NO_LOAD)
    }

    /// `sel` is `Select(LaneBit(exec), new, x)` for a block's `exec`: a register write keeping `x` in skipped lanes,
    /// wherever opt placed it; v1 reads such a write as a new definition.
    fn write_keeps(&self, m: &Module, sel: ValueId, x: ValueId) -> bool {
        let Op::Select { condition, yes, no } = m.values[sel.index()].op else {
            return false;
        };
        no == x && yes != x && lane_mask(m, condition).is_some_and(|l| self.execs.contains(&same_type_source(m, l)))
    }
}

/// Post-optimization binding: merge homogeneous alternatives, then key every access by its view.
pub(crate) fn bind(m: &mut Module, _native: &NativeProgram) -> Result<(), V2Error> {
    let (_, merged) = merge_alternatives(m);
    let mem_indices: Vec<usize> = m
        .values
        .iter()
        .enumerate()
        .filter_map(|(i, v)| matches!(&v.op, Op::Mem(a) if a.descriptor.is_some()).then_some(i))
        .collect();
    if !mem_indices.is_empty() {
        let needs_flow = mem_indices.iter().any(|&i| {
            matches!(&m.values[i].op, Op::Mem(a) if strong_evidence(a).is_none())
        });
        let comps = needs_flow.then(|| {
            let flow = DataFlow::of(m);
            view_comps_for(m, &flow, &mem_indices)
        });
        let mut keys = Vec::with_capacity(mem_indices.len());
        for &i in &mem_indices {
            let Op::Mem(a) = &m.values[i].op else { continue };
            let Some(d) = a.descriptor else { continue };
            let Ty::Desc(kind) = m.values[d.index()].ty else {
                return Err(refuse(
                    Phase::Bind,
                    "descriptor operand without a descriptor type",
                ));
            };
            let key = origin_key(m, d).map(|origin| ViewKey {
                origin,
                kind,
                comp: match &comps {
                    Some(c) => c[&ValueId(i as u32)],
                    None => strong_evidence(a).expect("strong evidence"),
                },
                role: access_role(a.op),
            });
            keys.push((i, key));
        }
        for (i, key) in keys {
            if let Op::Mem(a) = &mut m.values[i].op {
                a.view = key;
            }
        }
    }
    // `Optimize::run` ends verified and `verify` never reads `view`: only a merge can break what it checks.
    if merged > 0 || cfg!(any(test, debug_assertions)) {
        m.verify()?;
    }
    Ok(())
}
