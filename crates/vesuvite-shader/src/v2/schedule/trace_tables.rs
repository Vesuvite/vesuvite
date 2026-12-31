use super::trace_exchange::Recorded;
use super::{ATOMIC_AND, ATOMIC_OR, EffectBinding, FUNCTION_CALL, GuardShape, RAY_ARGS, Step, data_export};
use crate::v2::ir::{
    Address, AtomicOp, FxMap, HostOp, ImageOp, IoOp, LodMode, MemAccess, MemOp, MemSpace, Module, Op, SampleKind, Ty, ValueId,
};
use crate::v2::wave::lower::SliceOwner;

/// Element `at` of a sub-dword field store: `OpAtomicAnd(pointer, keep)` then `OpAtomicOr(pointer, placed)`.
pub(super) fn field_atomic(at: usize, [pointer, keep, placed]: [u32; 3], (op, p, value): (u16, u32, Option<u32>)) -> bool {
    let want = [(ATOMIC_AND, keep), (ATOMIC_OR, placed)];
    p == pointer && want.get(at).is_some_and(|&(o, v)| o == op && value == Some(v))
}

/// One traced memory instruction, as a paired binding element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Seen {
    Word { pointer: u32, value: u32, load: bool },
    Atomic { op: u16, pointer: u32, result: u32, scope: u32, semantics: [u32; 2], value: Option<u32>, comparator: Option<u32> },
    Image { op: u16, image: u32, coord: u32, texel: u32 },
    Call { function: u32, result: u32, args: [u32; RAY_ARGS] },
}

impl Seen {
    pub(super) fn of(op: u16, args: &[u32]) -> Option<Self> {
        Some(match (op, args) {
            (FUNCTION_CALL, [_, result, function, rest @ ..]) => Seen::Call {
                function: *function,
                result: *result,
                args: rest.try_into().ok()?,
            },
            (61, [_, value, pointer, ..]) => Seen::Word { pointer: *pointer, value: *value, load: true },
            (62, [pointer, value, ..]) => Seen::Word { pointer: *pointer, value: *value, load: false },
            (227, [_, result, pointer, scope, semantics]) => Seen::Atomic {
                op,
                pointer: *pointer,
                result: *result,
                scope: *scope,
                semantics: [*semantics; 2],
                value: None,
                comparator: None,
            },
            (228, [pointer, scope, semantics, value]) => Seen::Atomic {
                op,
                pointer: *pointer,
                result: *value,
                scope: *scope,
                semantics: [*semantics; 2],
                value: Some(*value),
                comparator: None,
            },
            (230 | 231, [_, result, pointer, scope, equal, unequal, value, comparator]) => Seen::Atomic {
                op,
                pointer: *pointer,
                result: *result,
                scope: *scope,
                semantics: [*equal, *unequal],
                value: Some(*value),
                comparator: Some(*comparator),
            },
            (229 | 234..=242 | 5614 | 5615 | 6035, [_, result, pointer, scope, semantics, value]) => Seen::Atomic {
                op,
                pointer: *pointer,
                result: *result,
                scope: *scope,
                semantics: [*semantics; 2],
                value: Some(*value),
                comparator: None,
            },
            (87..=98 | 103 | 105, [_, texel, image, coord, ..]) => Seen::Image {
                op,
                image: *image,
                coord: *coord,
                texel: *texel,
            },
            (104 | 106 | 107, [_, texel, image]) => Seen::Image { op, image: *image, coord: 0, texel: *texel },
            (99, [image, coord, texel, ..]) => Seen::Image { op, image: *image, coord: *coord, texel: *texel },
            _ => return None,
        })
    }
}

pub(super) const IMAGE_FETCH: u16 = 95;

/// An explicit-level gather, which SPIR-V cannot express as one `OpImageGather`: it binds as an image footprint.
pub(super) fn footprint_gather(a: &MemAccess) -> bool {
    matches!(a.op, MemOp::Image(ImageOp::Gather4 { kind: SampleKind::Plain, lod: LodMode::Lod, clamp: false }))
}

/// SPIR-V opcodes that may carry an IR image effect as one instruction.
pub(super) fn image_opcodes(a: &MemAccess, typed: bool) -> &'static [u16] {
    match a.op {
        _ if footprint_gather(a) => &[],
        MemOp::Image(ImageOp::Store { .. }) => &[99],
        MemOp::Image(ImageOp::Load { .. }) => &[95, 98],
        MemOp::Image(ImageOp::Sample { .. }) => &[87, 88, 89, 90],
        MemOp::Image(ImageOp::Gather4 { .. }) => &[96, 97],
        MemOp::Image(ImageOp::GetLod) => &[105],
        MemOp::Image(ImageOp::GetResinfo) => &[103, 104],
        MemOp::Load if typed => &[95, 98],
        MemOp::Store if typed => &[99],
        _ => &[],
    }
}

/// The SPIR-V atomic opcode an IR atomic lowers to; every non-native operation is a compare-exchange loop.
pub(super) fn atomic_opcode(op: AtomicOp) -> u16 {
    match op {
        AtomicOp::Swap => 229,
        AtomicOp::Add => 234,
        AtomicOp::Sub => 235,
        AtomicOp::SMin => 236,
        AtomicOp::UMin => 237,
        AtomicOp::SMax => 238,
        AtomicOp::UMax => 239,
        AtomicOp::And => 240,
        AtomicOp::Or => 241,
        AtomicOp::Xor => 242,
        _ => 230,
    }
}

/// Dword groups of a paired load or store: `ds_read2`/`ds_write2` split into two elements, everything else is one run.
pub(super) fn word_groups(a: &MemAccess, ty: Ty) -> Option<Vec<u32>> {
    let bits = ty.bits()?;
    if matches!(a.address, Address::Lds { .. }) && matches!(ty, Ty::V(_, 2)) {
        let per = bits / 64;
        return (per > 0).then(|| vec![per, per]);
    }
    Some(vec![bits.div_ceil(32).max(1)])
}

/// The effect changes state another invocation or the host can observe.
pub(super) fn writes(op: &Op) -> bool {
    match op {
        Op::Mem(a) => {
            a.space != MemSpace::Private
                && matches!(
                    a.op,
                    MemOp::Store | MemOp::Atomic { .. } | MemOp::Image(ImageOp::Store { .. })
                )
        }
        Op::Io(io) => match io.op {
            IoOp::Export { .. } => data_export(&io.op),
            IoOp::Kill { .. } | IoOp::Demote | IoOp::GsAllocReq { .. } => true,
            _ => false,
        },
        Op::Host(HostOp::LoopReport { .. }) => true,
        _ => false,
    }
}

/// `(has result type, has result id)` for every opcode the trace admits; anything else refuses.
pub(super) fn shape(op: u16) -> Option<(bool, bool)> {
    Some(match op {
        2..=6 | 8 | 10 | 14..=17 | 39 | 56 | 62..=64 | 71 | 72 | 74 | 75 | 99 | 218..=221
        | 224 | 225 | 228 | 246 | 247 | 249..=257 | 317 | 330..=332 | 4416 | 4473..=4476
        | 5294 | 5295 | 5380 => (false, false),
        7 | 11 | 19..=38 | 73 | 248 | 4472 | 5341 => (false, true),
        1 | 12 | 41..=46 | 48..=52 | 54 | 55 | 57 | 59..=61 | 65..=70 | 77..=84 | 86..=98
        | 100..=107 | 109..=124 | 126..=152 | 154..=191 | 194..=205 | 207..=215 | 227
        | 229..=242 | 245 | 333..=366 | 400..=403 | 4421 | 4422 | 4428..=4432 | 4447 | 4477
        | 4479 | 5110 | 5111 | 5381 | 5614 | 5615 | 6016..=6031 | 6035 => (true, true),
        _ => return None,
    })
}

pub(super) fn terminator(op: u16) -> bool {
    matches!(op, 249..=255 | 4416)
}

/// Declarations that belong to the module, never inside a function.
pub(super) fn module_only(op: u16) -> bool {
    matches!(
        op,
        2..=7 | 10 | 11 | 14..=17 | 19..=39 | 41..=46 | 48..=52 | 71..=75 | 330..=332 | 4472 | 5341
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Bool,
    Word,
    Pointer { storage: u32, pointee: u32 },
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Def {
    Unset,
    TypeBool,
    TypeWord,
    TypePointer { storage: u32, pointee: u32 },
    TypeOther,
    Value { ty: u32, root: u32, has_bits: bool },
    Label,
    Function,
    Other,
}

impl Def {
    #[inline]
    pub(super) fn kind(self) -> Option<Kind> {
        match self {
            Def::TypeBool => Some(Kind::Bool),
            Def::TypeWord => Some(Kind::Word),
            Def::TypePointer { storage, pointee } => Some(Kind::Pointer { storage, pointee }),
            Def::TypeOther => Some(Kind::Other),
            _ => None,
        }
    }
}

/// One emitted operand of one paired effect: G derives each afresh per effect, so identity is per effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Operand {
    Predicate(ValueId),
    /// Address group `n` (the first dword's pointer, or an image's coordinate and handle).
    Address(ValueId, u8),
    /// Dword `k` of the data read or written, an atomic's result (`0`) and source (`1`), or a texel.
    Word(ValueId, u32),
}

/// One SPIR-V root per (slice owner, operand); a root crosses halves only where every operand it serves is proven equal in both.
#[derive(Default)]
pub(super) struct OperandMap {
    ids: FxMap<(SliceOwner, Operand), u32>,
    halves: FxMap<u32, (SliceOwner, bool)>,
}

impl OperandMap {
    pub(super) fn bind(&mut self, owner: SliceOwner, operand: Operand, root: u32, shared: bool) -> bool {
        if *self.ids.entry((owner, operand)).or_insert(root) != root {
            return false;
        }
        let (half, all_shared) = self.halves.entry(root).or_insert((owner, shared));
        *all_shared &= shared;
        *half == owner || *all_shared
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Block {
    None,
    /// `leading`: only `OpPhi` (or, in a function's first block, `OpVariable`) seen so far.
    Open { leading: bool, first: bool },
    /// The previous instruction was a merge; a branch must follow.
    Merge(u16),
}

/// A paired binding and the elements traced for it so far.
pub(super) struct Progress<'a> {
    pub(super) binding: &'a EffectBinding,
    pub(super) seen: Vec<Seen>,
}

impl<'a> Progress<'a> {
    pub(super) fn new(binding: &'a EffectBinding) -> Self {
        Self { binding, seen: Vec::new() }
    }

    pub(super) fn complete(&self) -> bool {
        self.seen.len() == self.binding.elements()
    }

    /// Record `seen` when it is the next element; `false` when it belongs to something else.
    pub(super) fn take(&mut self, seen: Seen) -> bool {
        if self.complete() || !self.binding.element(self.seen.len(), &seen) {
            return false;
        }
        self.seen.push(seen);
        true
    }
}

/// Where a multi-wave mesh entry is in its frame around the body (`interface::mesh_entry` / `mesh_exit`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Frame {
    /// `OpSetMeshOutputsEXT`, owner `Output` inits and the `Workgroup` count zero, closed by one barrier.
    Entry { counts: bool },
    /// Under `Threads`: `OpSetMeshOutputsEXT`, then `stores` more owner `Output` inits, the last pair in a selection where `guarded`.
    Alone { allocated: bool, stores: u32, guarded: bool },
    Body,
    /// After the exit block's last step: one barrier, then only `Output` cull stores up to its `OpReturn`.
    Exit,
    /// Past the exit's `OpReturn`: later blocks trace as the body, without a second frame.
    Done,
}

impl Frame {
    /// The entry of one thread's frame: an index and a cull init for each primitive slot it owns.
    pub(super) fn alone(m: &Module) -> Option<Self> {
        let group = m.workgroup_size?.into_iter().try_fold(1u32, u32::checked_mul).filter(|&n| n > 0)?;
        let (_, primitives, _) = m.interface.mesh?;
        Some(Self::Alone { allocated: false, stores: 2 * primitives.div_ceil(group), guarded: primitives % group != 0 })
    }
}

/// Opcodes and scopes the trace checks collective and lowered serial patterns through.
pub(super) const LOGICAL_OR: u16 = 166;
pub(super) const LOGICAL_AND: u16 = 167;
pub(super) const LOGICAL_NOT: u16 = 168;
pub(super) const SELECT: u16 = 169;
pub(super) const I_EQUAL: u16 = 170;
pub(super) const SHIFT_RIGHT_LOGICAL: u16 = 194;
pub(super) const U_LESS_THAN: u16 = 176;
pub(super) const BITCAST: u16 = 124;
pub(super) const PHI: u16 = 245;
pub(super) const ELECT: u16 = 333;
pub(super) const ANY: u16 = 335;
pub(super) const BROADCAST: u16 = 337;
pub(super) const BROADCAST_FIRST: u16 = 338;
pub(super) const BALLOT: u16 = 339;
pub(super) const BALLOT_FIND_LSB: u16 = 343;
pub(super) const BALLOT_FIND_MSB: u16 = 344;
pub(super) const SHIFT_LEFT_LOGICAL: u16 = 196;
pub(super) const BITWISE_XOR: u16 = 198;
pub(super) const BITWISE_AND: u16 = 199;
pub(super) const NOT: u16 = 200;
pub(super) const GROUP_I_ADD: u16 = 349;
pub(super) const EXT_INST: u16 = 12;
pub(super) const I_ADD: u16 = 128;
pub(super) const F_ADD: u16 = 129;
pub(super) const I_SUB: u16 = 130;
pub(super) const I_MUL: u16 = 132;
pub(super) const U_GREATER_THAN: u16 = 172;
pub(super) const U_GREATER_THAN_EQUAL: u16 = 174;
pub(super) const F_ORD_EQUAL: u16 = 180;
pub(super) const ATOMIC_LOAD: u16 = 227;
/// What `mem_cas_loop` bodies compute a loop-lowered atomic's new value with (`emit_atomic`).
pub(super) const CAS_BODY: [u16; 11] =
    [SELECT, I_EQUAL, LOGICAL_OR, BITCAST, EXT_INST, I_ADD, F_ADD, I_SUB, U_GREATER_THAN, U_GREATER_THAN_EQUAL, F_ORD_EQUAL];
pub(super) const SUBGROUP: u32 = 3;

/// Storage classes the mesh frame writes.
pub(super) const OUTPUT: u32 = 3;
pub(super) const WORKGROUP: u32 = 4;

pub(super) struct Diamond<'a> {
    pub(super) claim: GuardShape,
    pub(super) step: usize,
    pub(super) writes: u32,
    pub(super) binding: Option<Progress<'a>>,
}

#[cfg(test)]
pub(super) struct IdTable<T> {
    pub(super) slots: Vec<Option<T>>,
    pub(super) overflow: FxMap<u32, T>,
}

#[cfg(test)]
impl<T: Copy> IdTable<T> {
    const MAX_DENSE: usize = 1 << 20;

    pub(super) fn with_bound(bound: u32) -> Self {
        let cap = (bound as usize).min(Self::MAX_DENSE);
        Self { slots: vec![None; cap], overflow: FxMap::default() }
    }

    #[inline]
    pub(super) fn get(&self, id: &u32) -> Option<&T> {
        let idx = *id as usize;
        if idx < self.slots.len() {
            self.slots[idx].as_ref()
        } else {
            self.overflow.get(id)
        }
    }

    #[inline]
    pub(super) fn insert(&mut self, id: u32, val: T) {
        let idx = id as usize;
        if idx < self.slots.len() {
            self.slots[idx] = Some(val);
        } else if idx < Self::MAX_DENSE {
            self.slots.resize(idx + 1, None);
            self.slots[idx] = Some(val);
        } else {
            self.overflow.insert(id, val);
        }
    }
}

// Compact 12-byte/slot def table with side map for scalar constant bits.
#[derive(Default)]
pub(super) struct DefTable {
    pub(super) slots: Vec<Def>,
    pub(super) overflow: FxMap<u32, Def>,
    pub(super) bits: FxMap<u32, u64>,
}

impl DefTable {
    const MAX_DENSE: usize = 1 << 20;

    pub(super) fn with_bound(bound: u32) -> Self {
        let cap = (bound as usize).min(Self::MAX_DENSE);
        Self { slots: vec![Def::Unset; cap], overflow: FxMap::default(), bits: FxMap::default() }
    }

    #[inline]
    pub(super) fn get(&self, id: u32) -> Def {
        let idx = id as usize;
        if idx < self.slots.len() {
            self.slots[idx]
        } else {
            self.overflow.get(&id).copied().unwrap_or(Def::Unset)
        }
    }

    #[inline]
    pub(super) fn contains_key(&self, id: u32) -> bool {
        self.get(id) != Def::Unset
    }

    #[inline]
    pub(super) fn bits(&self, id: u32) -> Option<u64> {
        match self.get(id) {
            Def::Value { has_bits: true, .. } => self.bits.get(&id).copied(),
            _ => None,
        }
    }

    #[inline]
    pub(super) fn insert_def(&mut self, id: u32, def: Def) {
        let idx = id as usize;
        if idx < self.slots.len() {
            self.slots[idx] = def;
        } else if idx < Self::MAX_DENSE {
            self.slots.resize(idx + 1, Def::Unset);
            self.slots[idx] = def;
        } else {
            self.overflow.insert(id, def);
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn insert_value(&mut self, id: u32, ty: u32, root: u32, bits: Option<u64>) {
        self.insert_def(id, Def::Value { ty, root, has_bits: bits.is_some() });
        if let Some(b) = bits {
            self.bits.insert(id, b);
        }
    }
}

/// Dense per-id `(use_count, last_user)` table indexed by SPIR-V id, capped by `bound` so large literals never grow it.
pub(super) struct UseTable {
    pub(super) bound: u32,
    pub(super) slots: Vec<(u32, u32)>,
    pub(super) overflow: FxMap<u32, (u32, u32)>,
}

impl Default for UseTable {
    fn default() -> Self {
        Self { bound: u32::MAX, slots: Vec::new(), overflow: FxMap::default() }
    }
}

impl UseTable {
    const MAX_DENSE: usize = 1 << 20;

    pub(super) fn with_bound(bound: u32) -> Self {
        let cap = (bound as usize).min(Self::MAX_DENSE);
        Self { bound, slots: vec![(0, 0); cap], overflow: FxMap::default() }
    }

    #[inline]
    pub(super) fn get(&self, id: &u32) -> Option<&(u32, u32)> {
        let idx = *id as usize;
        if idx < self.slots.len() {
            (self.slots[idx].0 > 0).then_some(&self.slots[idx])
        } else {
            self.overflow.get(id)
        }
    }

    #[inline]
    pub(super) fn bump(&mut self, id: u32, user: u32) {
        if id >= self.bound {
            return;
        }
        let idx = id as usize;
        if idx < self.slots.len() {
            let u = &mut self.slots[idx];
            *u = (u.0 + 1, user);
        } else if idx < Self::MAX_DENSE {
            self.slots.resize(idx + 1, (0, 0));
            self.slots[idx] = (1, user);
        } else {
            let u = self.overflow.entry(id).or_default();
            *u = (u.0 + 1, user);
        }
    }
}

pub(super) enum StepPos {
    One(usize),
    Many(Vec<usize>),
}

pub(super) struct StepIndex(FxMap<Step, StepPos>);

impl StepIndex {
    pub(super) fn of(steps: &[Step]) -> Self {
        let mut map: FxMap<Step, StepPos> = FxMap::default();
        map.reserve(steps.len());
        for (i, &step) in steps.iter().enumerate() {
            match map.entry(step) {
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(StepPos::One(i));
                }
                std::collections::hash_map::Entry::Occupied(mut e) => match e.get_mut() {
                    StepPos::One(first) => {
                        let first = *first;
                        *e.get_mut() = StepPos::Many(vec![first, i]);
                    }
                    StepPos::Many(list) => list.push(i),
                },
            }
        }
        Self(map)
    }

    pub(super) fn find_from(&self, step: &Step, cursor: usize) -> Option<usize> {
        match self.0.get(step)? {
            &StepPos::One(i) => (i >= cursor).then_some(i),
            StepPos::Many(indices) => {
                let k = indices.partition_point(|&i| i < cursor);
                indices.get(k).copied()
            }
        }
    }
}

/// `mem_cas_loop`: `old` heads the loop, the CAS in `body` returns `got`, `seen` (it, or a copy) is the back edge from `cont`.
#[derive(Clone, Copy)]
pub(super) struct CasLoop {
    pub(super) old: u32,
    pub(super) got: u32,
    pub(super) seen: u32,
    pub(super) body: u32,
    pub(super) merge: u32,
    pub(super) cont: u32,
}

/// Per emitted export word, whether its data is equal in both halves: word `k` stores channel `k` alone when there is
/// one datum per word; otherwise (the primitive's indices and cull flag) every word mixes all of the data.
pub(super) fn export_word_sharing(data: &[ValueId], words: usize, shared: impl Fn(ValueId) -> bool) -> Vec<bool> {
    if data.len() == words {
        return data.iter().map(|&d| shared(d)).collect();
    }
    vec![data.iter().all(|&d| shared(d)); words]
}

/// Keep the operands of addressing results (`OpAccessChain`, `OpArrayLength`, `OpConvertUToPtr`, `OpIAdd`) and of the
/// logical, select, compare and subgroup results the trace proves shapes through; `args` are `[ty, id, operands..]`.
pub(super) fn record_operands<'a>(
    addressing: &mut FxMap<u32, (u16, &'a [u32])>,
    collective: &mut FxMap<u32, (u16, &'a [u32])>,
    recorded: Recorded,
    op: u16,
    id: u32,
    args: &'a [u32],
) {
    let operands = args.get(2..).unwrap_or_default();
    if recorded.addressing(op) {
        addressing.insert(id, (op, operands));
    }
    if recorded.collective(op) {
        collective.insert(id, (op, operands));
    }
}

pub(super) const LOAD: u16 = 61;
pub(super) const ARRAY_LENGTH: u16 = 68;

/// Count every `<id>` operand of one entry-function instruction, forward references included, and remember each id's
/// last user's result id (0 for none).
pub(super) fn record_uses(uses: &mut UseTable, op: u16, args: &[u32]) {
    let Some((typed, result)) = shape(op) else {
        return;
    };
    let user = if result { args.get(usize::from(typed)).copied().unwrap_or(0) } else { 0 };
    for &a in id_operands(op, args.get(usize::from(typed) + usize::from(result)..).unwrap_or_default()) {
        uses.bump(a, user);
    }
}

/// The `<id>` operands among an instruction's operands past its result type and id; an opcode with no known literal
/// layout counts every word, which can only over-count (fail closed).
pub(super) fn id_operands(op: u16, operands: &[u32]) -> impl Iterator<Item = &u32> {
    let (ids, literal) = match op {
        // OpLine, OpLoad, OpCompositeExtract, OpSelectionMerge: trailing literals.
        8 | LOAD | 81 | 247 => (1, None),
        // OpStore, OpCopyMemory, OpVectorShuffle, OpCompositeInsert, OpLoopMerge, OpSwitch (selector, default).
        62 | 63 | 79 | 82 | 246 | 251 => (2, None),
        // OpCopyMemorySized, OpBranchConditional (branch weights).
        64 | 250 => (3, None),
        // OpExtInst's instruction number, a group op's `GroupOperation`, OpVariable's storage class.
        EXT_INST | 342 | 349..=364 => (usize::MAX, Some(1)),
        59 => (usize::MAX, Some(0)),
        // The `ImageOperands` mask of image sample, fetch, gather, read and write.
        87 | 88 | 91 | 92 | 95 | 98 => (usize::MAX, Some(2)),
        89 | 90 | 93 | 94 | 96 | 97 | 99 => (usize::MAX, Some(3)),
        _ => (usize::MAX, None),
    };
    operands.iter().take(ids).enumerate().filter(move |&(i, _)| Some(i) != literal).map(|(_, a)| a)
}
