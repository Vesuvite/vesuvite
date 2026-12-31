use super::predicates::pair_shared;
use super::trace_tables::{id_operands, shape};
use super::{EmittedLayout, Step};
use crate::v2::host::{HalfOrigin, SliceOwner};
use crate::v2::ir::{FxMap, Module, Op, Ty, ValueId};
use crate::v2::wave::pairs::PairPlan;

/// The halves of a lane pair whose own values something is made of: bit `h` for half `h`, none for what both halves share.
type Halves = u8;

/// The halves IR value `v` is private to.
fn halves_of(m: &Module, pairs: &PairPlan, half_origin: &[HalfOrigin], v: ValueId) -> Halves {
    match half_origin.get(v.index()).map(|o| o.owner) {
        Some(SliceOwner::Slice(half)) if !matches!(m.values[v.index()].op, Op::Bits(_)) && !pair_shared(pairs, half_origin, v) => 1 << half,
        _ => 0,
    }
}

/// What every emitted id of the entry is made of, through all the arithmetic between IR values: a pointer's root names the pointer,
/// not the index inside it, so an access chain over the other half's dword is told from its own only here.
#[derive(Default)]
pub(super) struct MadeOf {
    /// By result id: the halves of the IR values it stands for; an IR value takes its halves from the host module, not from its operands.
    values: FxMap<u32, Halves>,
    /// The other results of the entry.
    made: FxMap<u32, Halves>,
    /// The halves the operands of the traced instruction are made of.
    read: Halves,
}

impl MadeOf {
    pub(super) fn new(m: &Module, pairs: Option<&PairPlan>, half_origin: &[HalfOrigin], layout: &EmittedLayout) -> Self {
        let Some(pairs) = pairs else { return Self::default() };
        let mut values: FxMap<u32, Halves> = FxMap::default();
        for &(_, v, id) in &layout.values {
            let halves = halves_of(m, pairs, half_origin, v);
            // One id for a shared value is shared; one for private values of both halves belongs to neither half's accesses.
            let all = values.entry(id).or_insert(halves);
            *all = if *all == 0 || halves == 0 { 0 } else { *all | halves };
        }
        Self { values, ..Self::default() }
    }

    /// A module-level result: a constant or variable, the same in both halves whatever values it stands for.
    pub(super) fn declared(&mut self, op: u16, args: &[u32]) {
        if let Some((typed, true)) = shape(op)
            && let Some(id) = args.get(usize::from(typed))
        {
            self.values.remove(id);
        }
    }

    /// An instruction of the entry. A phi's operand from a later block counts where it is an IR value's.
    pub(super) fn traced(&mut self, op: u16, args: &[u32]) {
        let Some((typed, result)) = shape(op) else { return };
        let operands = args.get(usize::from(typed) + usize::from(result)..).unwrap_or_default();
        self.read = id_operands(op, operands).fold(0, |all, &id| all | self.of(id));
        if result
            && self.read != 0
            && let Some(&id) = args.get(usize::from(typed))
        {
            self.made.insert(id, self.read);
        }
    }

    pub(super) fn of(&self, id: u32) -> Halves {
        self.values.get(&id).or_else(|| self.made.get(&id)).copied().unwrap_or(0)
    }
}

impl super::trace::EmissionTrace<'_> {
    /// Every operand of the instruction being traced, an element of paired access `step`, is made of its own half's values.
    pub(super) fn reads_own_half(&self, step: &Step) -> bool {
        self.made_for(step, self.made_of.read)
    }

    /// `halves` are `step`'s own, or those of values the host module itself gives it.
    pub(super) fn made_for(&self, step: &Step, halves: Halves) -> bool {
        let (Some(pairs), Some(SliceOwner::Slice(half))) = (self.pairs, self.slice_owner(step.value)) else { return true };
        let m = self.module;
        let operands = m.values[step.value.index()].op.operands().filter(|x| m.values[x.index()].ty != Ty::Effect);
        let given = operands.fold(1 << half, |all, x| all | halves_of(m, pairs, self.half_origin, x));
        halves & !given == 0
    }
}
