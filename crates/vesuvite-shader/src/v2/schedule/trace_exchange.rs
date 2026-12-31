use super::trace::EmissionTrace;
use super::trace_tables::{
    ARRAY_LENGTH, ANY, ATOMIC_LOAD, BALLOT, BALLOT_FIND_LSB, BALLOT_FIND_MSB, BITCAST, BITWISE_AND, BITWISE_XOR,
    BROADCAST, BROADCAST_FIRST, ELECT, EXT_INST, F_ADD, F_ORD_EQUAL, GROUP_I_ADD, I_ADD, I_EQUAL, I_MUL, I_SUB,
    Kind, LOGICAL_AND, LOGICAL_NOT, LOGICAL_OR, NOT, PHI, SELECT, SHIFT_LEFT_LOGICAL, SHIFT_RIGHT_LOGICAL,
    U_GREATER_THAN, U_GREATER_THAN_EQUAL, U_LESS_THAN, WORKGROUP,
};
use super::{ATOMIC_OR, ATOMIC_STORE, Action, Lanes, Step};
use crate::v2::host::VOTE_RING_SLOTS;
use crate::v2::ir::{FxMap, FxSet, HostOp, HostScope, Op, ValueId};

/// Dedicated `SplitExchange` 2-slot ping-pong scratch certification; epoch `e`
/// lives in physical slot `e & 1`, and `exchange_slot` loads are keyed by the epoch they were loaded in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum ExchangeScratch {
    /// No unpublished scratch write and no pending slot toggle.
    #[default]
    Idle,
    /// Scratch writes of `epoch`, every one indexed by a slot id loaded in it, ahead of its publication barrier.
    Publishing { epoch: u64 },
    /// `epoch`'s publication barrier passed; `toggled` marks `exchange_slot = slot_id ^ 1` stored, opening `epoch + 1`.
    Published { epoch: u64, toggled: bool },
}

/// The `SplitExchange` ping-pong ledger: which epoch each `exchange_slot` load belongs to and which epochs stay readable.
#[derive(Debug, Default)]
pub(super) struct PingPong {
    /// The epoch the next scratch publication belongs to, bumped by each slot toggle.
    pub(super) epoch: u64,
    /// Each `OpLoad` of `exchange_slot` and the epoch it was loaded in.
    pub(super) loads: FxMap<u32, u64>,
    /// Per physical slot (`epoch & 1`): the epoch whose publication it still holds readably.
    pub(super) published: [Option<u64>; 2],
    pub(super) state: ExchangeScratch,
}

impl PingPong {
    pub(super) fn slot_loaded(&mut self, id: u32) {
        self.loads.insert(id, self.epoch);
    }

    /// A scratch store indexed by slot id `slot`, ahead of a publish barrier: every store of one epoch shares its publication.
    pub(super) fn store(&mut self, slot: u32) -> bool {
        let Some(&load) = self.loads.get(&slot) else {
            return false;
        };
        match self.state {
            ExchangeScratch::Idle | ExchangeScratch::Published { toggled: true, .. } if load == self.epoch => {
                self.published[(load & 1) as usize] = None;
                self.state = ExchangeScratch::Publishing { epoch: load };
                true
            }
            ExchangeScratch::Publishing { epoch } => load == epoch,
            _ => false,
        }
    }

    /// A scratch load indexed by slot id `slot`: its epoch's physical slot still holds that epoch's publication.
    pub(super) fn load(&self, slot: u32) -> bool {
        self.loads.get(&slot).is_some_and(|&e| self.published[(e & 1) as usize] == Some(e))
    }

    /// `exchange_slot = a ^ b`: right after a publication, one operand a slot id of the published epoch, the other `1`.
    pub(super) fn toggle(&mut self, [a, b]: [u32; 2], is_one: impl Fn(u32) -> bool) -> bool {
        let ExchangeScratch::Published { epoch, toggled: false } = self.state else {
            return false;
        };
        let of_epoch = |id: u32| self.loads.get(&id) == Some(&epoch);
        let ok = (of_epoch(a) && is_one(b)) || (of_epoch(b) && is_one(a));
        if ok {
            self.epoch += 1;
            self.state = ExchangeScratch::Published { epoch, toggled: true };
        }
        ok
    }

    /// A workgroup barrier step `action`; `false` refuses it.
    pub(super) fn barrier(&mut self, action: Action) -> bool {
        self.state = match (action, self.state) {
            (Action::Exchange { publish: true }, ExchangeScratch::Publishing { epoch }) => {
                // Past this barrier a faster wave may toggle and overwrite the other slot, so its older epoch turns unreadable.
                self.published[((epoch + 1) & 1) as usize] = None;
                self.published[(epoch & 1) as usize] = Some(epoch);
                ExchangeScratch::Published { epoch, toggled: false }
            }
            (
                Action::Barrier | Action::Exchange { .. },
                ExchangeScratch::Idle | ExchangeScratch::Published { toggled: true, .. },
            ) => ExchangeScratch::Idle,
            _ => return false,
        };
        true
    }

    /// No publication or toggle is left pending.
    pub(super) fn settled(&self) -> bool {
        matches!(self.state, ExchangeScratch::Idle | ExchangeScratch::Published { toggled: true, .. })
    }
}

/// The elected publications of a `SplitExchange` route: `select(elected, slot word, private word)` indices.
#[derive(Debug, Default)]
pub(super) struct ElectedPublishes {
    /// First private dword of the scratch: one word per invocation follows.
    base: Option<u32>,
    /// `base + invocation index`: a word no other invocation touches.
    private: FxSet<u32>,
    /// Each elected index and its slot word.
    words: FxMap<u32, u32>,
}

impl ElectedPublishes {
    pub(super) fn new(base: Option<u32>) -> Self {
        Self { base, ..Self::default() }
    }

    /// The slot word a store index publishes: an elected index's, else the index itself.
    fn slot_word(&self, index: u32) -> u32 {
        self.words.get(&index).copied().unwrap_or(index)
    }
}

/// Which operand records the route's proofs read; others are never recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Recorded {
    /// Lane pairs: every addressing and collective shape the paired and lowered-serial proofs read.
    All,
    /// Exchange scratch or vote: access chains (`base_variable`), plus the slot index math when `slot_math`.
    Exchange { slot_math: bool },
    Nothing,
}

impl Recorded {
    pub(super) fn addressing(self, op: u16) -> bool {
        match self {
            Recorded::All => matches!(op, 65 | ARRAY_LENGTH | 120 | 128),
            Recorded::Exchange { .. } => op == 65,
            Recorded::Nothing => false,
        }
    }

    pub(super) fn collective(self, op: u16) -> bool {
        match self {
            Recorded::All => matches!(
                op,
                LOGICAL_OR | LOGICAL_AND | LOGICAL_NOT | SELECT | I_EQUAL | SHIFT_RIGHT_LOGICAL | U_LESS_THAN | BITCAST | PHI | ELECT
                    | ANY | BROADCAST | BROADCAST_FIRST | BALLOT | BALLOT_FIND_LSB | GROUP_I_ADD | EXT_INST | I_ADD | I_MUL | F_ADD | I_SUB
                    | U_GREATER_THAN | U_GREATER_THAN_EQUAL | F_ORD_EQUAL | ATOMIC_LOAD | BALLOT_FIND_MSB | SHIFT_LEFT_LOGICAL
                    | BITWISE_AND | BITWISE_XOR | NOT
            ),
            Recorded::Exchange { slot_math: true } => matches!(op, I_ADD | I_MUL | BITWISE_XOR),
            Recorded::Exchange { slot_math: false } | Recorded::Nothing => false,
        }
    }
}

impl<'a> EmissionTrace<'a> {
    /// `OpVariable` of the exchange scratch: `Workgroup` storage of `u32[words]`.
    pub(super) fn scratch_declaration(&mut self, args: &[u32]) -> bool {
        let (Some((_, words)), &[ty, _, WORKGROUP]) = (self.scratch, args) else {
            return false;
        };
        let Some(Kind::Pointer { storage: WORKGROUP, pointee }) = self.kind(ty) else {
            return false;
        };
        let Some(&(element, length)) = self.arrays.get(&pointee) else {
            return false;
        };
        let declared = self.kind(element) == Some(Kind::Word) && self.value(length).and_then(|v| v.2) == Some(u64::from(words));
        self.scratch_declared |= declared;
        declared
    }

    /// The variable an access-chain pointer is based on.
    pub(super) fn base_variable(&self, mut pointer: u32) -> u32 {
        while let Some((65, operands)) = self.addressing.get(&pointer) {
            match operands.first() {
                Some(&base) => pointer = base,
                None => break,
            }
        }
        pointer
    }

    /// `OpVariable` of the rendezvous vote ring: `Workgroup` storage of `u32[VOTE_RING_SLOTS]`
    /// (requiring an `OpConstantNull` initializer iff 1-barrier `zero_init_workgroup_memory` is active).
    pub(super) fn vote_declaration(&mut self, args: &[u32]) -> bool {
        let (ty, init) = match args {
            &[ty, _, WORKGROUP] if !self.exchange_vote_zero_init => (ty, None),
            &[ty, _, WORKGROUP, init] if self.exchange_vote_zero_init => (ty, Some(init)),
            _ => return false,
        };
        let Some(Kind::Pointer { storage: WORKGROUP, pointee }) = self.kind(ty) else {
            return false;
        };
        let init_ok = match init {
            None => true,
            Some(id) => self.constant_nulls.contains(&id) && self.value(id).map(|v| v.0) == Some(pointee),
        };
        let Some(&(element, length)) = self.arrays.get(&pointee) else {
            return false;
        };
        let ring = self.kind(element) == Some(Kind::Word) && self.value(length).and_then(|v| v.2) == Some(u64::from(VOTE_RING_SLOTS));
        let ok = ring && init_ok;
        self.exchange_vote_declared |= ok;
        ok
    }

    /// `OpVariable` of the ping-pong slot toggle: `Function` storage of `u32` initialized to constant `0`.
    pub(super) fn slot_declaration(&mut self, args: &[u32]) -> bool {
        let &[ty, _, 7, init] = args else {
            return false;
        };
        let Some(Kind::Pointer { storage: 7, pointee }) = self.kind(ty) else {
            return false;
        };
        let ok = self.kind(pointee) == Some(Kind::Word) && self.value(init).and_then(|v| v.2) == Some(0);
        self.exchange_slot_declared |= ok;
        ok
    }

    /// The single index of an access chain into the scratch.
    fn scratch_index(&self, pointer: u32) -> Option<u32> {
        match self.addressing.get(&pointer)? {
            &(65, &[_, index]) => Some(index),
            _ => None,
        }
    }

    /// Trace a scratch dword index back through affine `OpIAdd`/`OpIMul` steps to a `slot_id` loaded from `exchange_slot`.
    fn scratch_slot_id(&self, index: u32) -> Option<u32> {
        trace_scratch_slot_id(&self.collective, &self.ping_pong.loads, index)
    }

    /// Record the private words and the elected indices that fall back to one.
    pub(super) fn elected_publish(&mut self, op: u16, args: &[u32]) {
        match (op, args) {
            (I_ADD, &[_, id, a, b]) => {
                let is_base = |x: u32| self.publishes.base.is_some() && self.defs.bits(x) == self.publishes.base.map(u64::from);
                if (is_base(a) && self.invocations.contains(b)) || (is_base(b) && self.invocations.contains(a)) {
                    self.publishes.private.insert(id);
                }
            }
            (SELECT, &[_, id, _, word, private]) if self.publishes.private.contains(&private) => {
                self.publishes.words.insert(id, word);
            }
            _ => {}
        }
    }

    /// The first barrier or exchange step at or after the cursor.
    pub(super) fn next_barrier_step(&self) -> Option<usize> {
        let at = self.next_barrier[self.cursor];
        (at < self.steps.len()).then_some(at)
    }

    /// A ping-pong scratch store: never under an emitter branch (Xid 109), ahead of a publish barrier, indexed by a slot id of the current epoch.
    pub(super) fn scratch_store(&mut self, pointer: u32) -> bool {
        if self.open.is_some() || self.loose.is_some() || !self.nested.is_empty() {
            return false;
        }
        if self.next_barrier_step().map(|at| self.steps[at].action) != Some(Action::Exchange { publish: true }) {
            return false;
        }
        let slot = self.scratch_index(pointer).and_then(|i| self.scratch_slot_id(self.publishes.slot_word(i)));
        slot.is_some_and(|slot| self.ping_pong.store(slot))
    }

    /// A ping-pong scratch load: indexed by a slot id whose epoch its physical slot still holds published.
    pub(super) fn scratch_load(&self, pointer: u32) -> bool {
        self.scratch_index(pointer).and_then(|i| self.scratch_slot_id(i)).is_some_and(|slot| self.ping_pong.load(slot))
    }

    /// A store to `exchange_slot`: only right after a publication barrier, toggling a slot id of the published epoch.
    pub(super) fn slot_toggle(&mut self, value: u32) -> bool {
        let Some(operands) = self.collective_args(value, BITWISE_XOR) else {
            return false;
        };
        let defs = &self.defs;
        let is_one = |id: u32| defs.bits(id) == Some(1);
        self.ping_pong.toggle(operands, is_one)
    }

    /// A write to the rendezvous vote ring: a slot zeroed by a store, or bits ORed in by an atomic whose result is read later (an unread one can crash NVIDIA's mesh compiler),
    /// on every lane of its block as `scratch_store`, ahead of a workgroup exchange barrier.
    pub(super) fn vote_write(&mut self, op: u16, args: &[u32]) -> bool {
        let known = match (op, args) {
            (ATOMIC_STORE, &[_, _, _, value]) => self.defs.bits(value) == Some(0),
            (ATOMIC_OR, &[_, found, ..]) => self.unread_vote.replace(found).is_none(),
            _ => false,
        };
        if !known {
            return false;
        }
        if self.open.is_some() || self.loose.is_some() || !self.nested.is_empty() {
            return false;
        }
        self.next_barrier_step().is_some_and(|at| {
            let step = self.steps[at];
            matches!(step.action, Action::Exchange { .. })
                && !matches!(
                    self.module.values[step.value.index()].op,
                    Op::Host(HostOp::WorkgroupBarrier { scope, .. }) if scope != HostScope::Workgroup
                )
        })
    }

    /// A store to `owner`'s broadcast slot: the plain store of its leader load, inside the load's step before its barrier.
    pub(super) fn leader_store(&self, op: u16, pointer: u32, owner: ValueId) -> bool {
        if op != 62 || self.storage(pointer) != Some(4) || self.open.is_some() || self.loose.is_some() {
            return false;
        }
        let load = Step { value: owner, lanes: Lanes::Native, action: Action::Load, exec: None, guard: None };
        let is_load = |s: &Step| Step { exec: None, guard: None, ..*s } == load;
        let bar = self.next_barrier[self.cursor];
        if bar < self.steps.len() {
            let bar_ok = match &self.module.values[self.steps[bar].value.index()].op {
                Op::Host(HostOp::WorkgroupBarrier { scope, .. }) => *scope == HostScope::Workgroup,
                _ => self.steps[bar].action == Action::Barrier,
            };
            if bar_ok
                && let Some(store_idx) = (self.cursor..bar).find(|&i| {
                    matches!(
                        self.module.values[self.steps[i].value.index()].op,
                        Op::Host(HostOp::LeaderBroadcastStore { after, .. }) if after.0 == owner
                    )
                })
                && let Some(load_idx) = (0..store_idx)
                    .rev()
                    .take_while(|&i| self.next_barrier[i] == bar)
                    .find(|&i| is_load(&self.steps[i]))
            {
                return !self.needs_guard(&self.steps[load_idx]) || load_idx < self.cursor;
            }
        }
        let plain = self.next_plain_barrier[self.cursor];
        plain < self.steps.len()
            && self.steps[plain].value == owner
            && self.steps[self.cursor..plain].iter().any(is_load)
    }
}

/// Trace a scratch dword index through affine `OpIAdd`/`OpIMul` steps to a single `slot_id` loaded from `exchange_slot`.
pub(super) fn trace_scratch_slot_id(
    collective: &FxMap<u32, (u16, &[u32])>,
    slot_loads: &FxMap<u32, u64>,
    index: u32,
) -> Option<u32> {
    let mut work = vec![index];
    let mut seen = FxSet::default();
    let mut found = None;
    while let Some(id) = work.pop() {
        if !seen.insert(id) {
            continue;
        }
        if slot_loads.contains_key(&id) {
            if found.replace(id).is_some_and(|old| old != id) {
                return None;
            }
            continue;
        }
        if let Some((op, ops)) = collective.get(&id)
            && matches!(*op, I_ADD | I_MUL)
        {
            work.extend(ops.iter().copied());
        }
    }
    found
}
