use super::predicates::glsl_import;
use super::trace_halves::MadeOf;
use super::trace_effects::written_pointer;
use super::trace_exchange::{ElectedPublishes, PingPong, Recorded};
use super::trace_invocation::InvocationIndex;
use super::trace_lds::{LdsInit, LdsInitPhase, Quad};
use super::trace_tables::{
    BITWISE_XOR, Block, Def, DefTable, Diamond, Frame, I_ADD, I_MUL, Kind, Operand, OperandMap,
    Progress, StepIndex, UseTable, module_only, record_operands, record_uses, shape, terminator,
};
use super::trace_views::ViewCoherence;
use super::trace_words::{WordAddress, WordFacts};
use super::{
    Action, DeviceOrder, EffectBinding, EmittedLayout, GuardShape, Lanes, Step, multi_wave_mesh,
    needs_lds_zero_init, uniform_exit,
};
use crate::HwStage;
use crate::v2::cfg::BlockId;
use crate::v2::contracts::{WaveModel, WavePlan};
use crate::v2::ir::{FxMap, FxSet, IoOp, Module, Op, ValueId};
use crate::v2::wave::lower::{HalfOrigin, LoweredSerialAtomic, LoweredSerialStore, SliceOwner};
use crate::v2::wave::pairs::PairPlan;

/// Re-derives F's effect contract from G's canonical SPIR-V: one id namespace, structured blocks, IR terminators,
/// guarded effect diamonds, barriers and per-half operand chains, all against the sealed plan.
pub(in crate::v2) struct EmissionTrace<'a> {
    pub(super) module: &'a Module,
    pub(super) pairs: Option<&'a PairPlan>,
    pub(super) bound: u32,
    pub(super) defs: DefTable,
    /// The operand records this route's proofs read (`addressing`, `collective`).
    pub(super) recorded: Recorded,
    /// Operands of `OpAccessChain`, `OpConvertUToPtr` and `OpIAdd` results, for dword-offset proofs.
    pub(super) addressing: FxMap<u32, (u16, &'a [u32])>,
    pub(super) function: Option<bool>,
    pub(super) function_labels: usize,
    pub(super) block: Block,
    pub(super) finished: bool,
    pub(super) steps: Vec<Step>,
    pub(super) step_index: StepIndex,
    /// Per step index (and `steps.len()`): the first barrier or exchange step at or after it, else `steps.len()`.
    pub(super) next_barrier: Vec<usize>,
    /// Per step index (and `steps.len()`): the first plain `Barrier` step at or after it, else `steps.len()`.
    pub(super) next_plain_barrier: Vec<usize>,
    /// `WaveSchedule::device_order`: the least form each barrier step may take.
    pub(super) device_order: &'a DeviceOrder,
    /// `Some` when `DeviceOrder::coherent` names a kind: its writable set-0 views must be `Coherent` or read by relaxed loads only.
    pub(super) views: Option<ViewCoherence>,
    pub(super) cursor: usize,
    pub(super) claims: std::iter::Peekable<std::slice::Iter<'a, GuardShape>>,
    pub(super) predicates_lowered: bool,
    pub(super) already_guarded: FxSet<ValueId>,
    pub(super) branchless_d3: FxSet<ValueId>,
    pub(super) bindings: std::iter::Peekable<std::slice::Iter<'a, EffectBinding>>,
    pub(super) operands: OperandMap,
    pub(super) ungated: FxSet<usize>,
    pub(super) window: u32,
    pub(super) open: Option<Diamond<'a>>,
    /// An ungated paired binding whose first elements were traced.
    pub(super) loose: Option<Progress<'a>>,
    pub(super) pending: Option<GuardShape>,
    pub(super) expect_label: Option<u32>,
    pub(super) current: u32,
    pub(super) order: Vec<BlockId>,
    pub(super) labels: FxMap<BlockId, u32>,
    pub(super) blocks: FxMap<u32, BlockId>,
    pub(super) next_block: usize,
    pub(super) segment: Option<BlockId>,
    pub(super) last_term: Option<&'a [u32]>,
    pub(super) extra: bool,
    pub(super) targeted: FxSet<u32>,
    pub(super) merges: FxSet<u32>,
    /// Footprint results not yet defined: they compose the fetches, so bind as their half's data once emitted.
    pub(super) gathered: FxMap<u32, (SliceOwner, ValueId, bool)>,
    pub(super) frame: Option<Frame>,
    /// The framed entry's uniform exit block and the end of its steps.
    pub(super) exit: Option<(BlockId, usize)>,
    /// `EmittedLayout::thread_counts`: a store to one is what an output allocation does.
    pub(super) thread_counts: Option<[u32; 2]>,
    /// Which of `thread_counts` the body has yet to store.
    pub(super) counts_owed: FxSet<u32>,
    pub(super) lds_init: Option<LdsInit>,
    pub(super) quad: Option<Quad>,
    /// `BuiltIn FragCoord` variables, and the entry's results the quad-bit test reads.
    pub(super) frag_coord: FxSet<u32>,
    pub(super) insts: FxMap<u32, (u16, &'a [u32])>,
    /// Operands of logical, select, phi and subgroup results, for lowered serial checks.
    pub(super) collective: FxMap<u32, (u16, &'a [u32])>,
    /// Each redirected paired load word and its address, whose sole use as `Select(ok, load, 0)` is checked once the entry ends.
    pub(super) redirects: Vec<(u32, WordAddress)>,
    /// Per traced `OpLoad` result: operands naming it and the last user's result id.
    pub(super) uses: UseTable,
    /// D3: set-0 SSBO loads may read unguarded at a sentinel-selected base (`V2Options::robust_ssbo_loads`).
    pub(super) robust_ssbo_loads: bool,
    /// The `OpExtInstImport "GLSL.std.450"` id, whose `UMin` clamps D3 dwords.
    pub(super) glsl: Option<u32>,
    /// The block label each entry `OpPhi` heads, each loop header's merge and continue, and each block's conditional branch.
    pub(super) phi_blocks: FxMap<u32, u32>,
    pub(super) loop_merges: FxMap<u32, (u32, u32)>,
    pub(super) conditions: FxMap<u32, [u32; 3]>,
    /// Each closed IR block's conditional terminator, which may sit under an emitter-internal label of the block.
    pub(super) ir_branches: FxMap<BlockId, [u32; 3]>,
    /// Instructions observed so far.
    pub(super) observed: usize,
    /// The innermost rule the running check broke.
    pub(super) failed: Option<TraceRule>,
    /// Each leader-broadcast slot and the load it publishes.
    pub(super) slots: FxMap<u32, ValueId>,
    /// The exchange scratch variable and its dword count, and whether its declaration was traced.
    pub(super) scratch: Option<(u32, u32)>,
    pub(super) scratch_declared: bool,
    /// Dedicated 2-slot ping-pong scratch state (`ExchangeScratch`) and its `Function` `u32` slot variable.
    pub(super) exchange_slot: Option<u32>,
    pub(super) exchange_slot_declared: bool,
    pub(super) ping_pong: PingPong,
    pub(super) publishes: ElectedPublishes,
    /// Merges of the emitter-internal selections and loops around the current label (tracked under exchange scratch or votes).
    pub(super) nested: Vec<u32>,
    pub(super) invocations: InvocationIndex,
    /// `Workgroup` `u32[VOTE_RING_SLOTS]` vote ring for multi-wave divergent rendezvous branches.
    pub(super) exchange_vote: Option<u32>,
    pub(super) exchange_vote_declared: bool,
    pub(super) exchange_vote_zero_init: bool,
    /// The result of a vote publish no `OpBitwiseOr` has read yet.
    pub(super) unread_vote: Option<u32>,
    /// `OpConstantNull` result ids (for Workgroup `shaderZeroInitializeWorkgroupMemory` checks).
    pub(super) constant_nulls: FxSet<u32>,
    pub(super) half_origin: &'a [HalfOrigin],
    pub(super) lowered_serial_stores: &'a [LoweredSerialStore],
    pub(super) lowered_serial_atomics: &'a [LoweredSerialAtomic],
    pub(super) has_lowered_mesh_exports: bool,
    pub(super) val_ids: FxMap<ValueId, u32>,
    pub(super) elected_writes: FxMap<BlockId, u32>,
    pub(super) elected_atomic_ptr: FxMap<BlockId, u32>,
    pub(super) elected_cas: FxMap<BlockId, (u32, u32, u32, u32, u32)>,
    /// Lane pairs: the halves each id is made of.
    pub(super) made_of: MadeOf,
    /// `OpTypeArray` element type and length id.
    pub(super) arrays: FxMap<u32, (u32, u32)>,
}

/// The trace rule an emitted instruction broke.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceRule {
    /// Ids, types and the structured block grammar.
    Structure,
    /// One id namespace: every result defined once, typed by a known type.
    Definition,
    ModuleLevel,
    FunctionEnd,
    /// Entry labels follow the scheduled block order.
    BlockOrder,
    /// Scheduled steps are reached in order.
    StepOrder,
    /// A block's terminator matches its IR terminator.
    Segment,
    /// A helper function writes memory or synchronizes.
    HelperEffect,
    LdsZeroInit,
    QuadPrologue,
    MeshFrame,
    GuardDiamond,
    Barrier,
    /// A paired access's instruction shapes.
    PairedBinding,
    Predicate,
    /// A per-half operand root disagrees with F's pair sharing.
    OperandBinding,
    /// A leader-broadcast slot written outside its load's step before its barrier.
    Broadcast,
    /// A writable set-0 view lacks `Coherent` under a device-ordering barrier without being held to relaxed loads.
    Coherence,
    /// Exchange scratch written outside a publishing site's step, inside a lane guard, or declared at another size.
    Exchange,
}

/// The first emitted instruction the trace refuses, by index in the module's instruction stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TraceMismatch {
    pub instruction: usize,
    pub opcode: u16,
    pub rule: TraceRule,
}

impl std::fmt::Display for TraceMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?} rule failed at instruction {} (opcode {})", self.rule, self.instruction, self.opcode)
    }
}

impl<'a> EmissionTrace<'a> {
    /// `None` when G's layout cannot describe the plan's schedule.
    pub fn new(
        plan: &'a WavePlan,
        bindings: &'a [EffectBinding],
        layout: &'a EmittedLayout,
        bound: u32,
    ) -> Option<Self> {
        let schedule = plan.schedule();
        let host = plan.host();
        let pairs = plan.route().pairs.as_ref();
        let mut steps = Vec::new();
        for b in &schedule.blocks {
            for &s in &b.steps {
                if s.action != Action::Compute {
                    steps.push(s);
                }
            }
        }
        let step_index = StepIndex::of(&steps);
        let mut already_guarded = FxSet::default();
        let mut branchless_d3 = FxSet::default();
        for (&v, p) in &host.mem_meta.mem_plan {
            if p.already_guarded {
                already_guarded.insert(v);
            }
            if p.branchless_d3 {
                branchless_d3.insert(v);
            }
        }
        let mut next_barrier = vec![steps.len(); steps.len() + 1];
        let mut next_plain_barrier = vec![steps.len(); steps.len() + 1];
        for (i, s) in steps.iter().enumerate().rev() {
            next_barrier[i] = if matches!(s.action, Action::Barrier | Action::Exchange { .. }) { i } else { next_barrier[i + 1] };
            next_plain_barrier[i] = if s.action == Action::Barrier { i } else { next_plain_barrier[i + 1] };
        }
        let mut labels = FxMap::default();
        let mut blocks = FxMap::default();
        labels.reserve(layout.blocks.len());
        blocks.reserve(layout.blocks.len());
        for &(b, l) in &layout.blocks {
            if l == 0 || labels.insert(b, l).is_some() || blocks.insert(l, b).is_some() {
                return None;
            }
        }
        let order: Vec<BlockId> = schedule.blocks.iter().map(|b| b.block).collect();
        let listed: Vec<BlockId> = layout.blocks.iter().map(|(b, _)| *b).collect();
        if order.is_empty() || !(listed == order || listed == order[1..]) {
            return None;
        }
        if (plan.model() == WaveModel::LanePairs) != pairs.is_some() {
            return None;
        }
        let broadcast = &schedule.broadcast_loads;
        let mut slots = FxMap::default();
        for &(v, slot) in &layout.broadcasts {
            if !broadcast.contains(&v) || slots.insert(slot, v).is_some() {
                return None;
            }
        }
        if slots.len() != broadcast.len() {
            return None;
        }
        let exchange = plan.route().exchange.as_ref();
        if (plan.model() == WaveModel::SplitExchange) != exchange.is_some() {
            return None;
        }
        let scratch = match (exchange.map_or(0, |x| x.bytes / 4), layout.exchange_scratch) {
            (0, None) => None,
            (words, Some(var)) if words > 0 => Some((var, words)),
            _ => return None,
        };
        let private_base = match (scratch, exchange) {
            (Some(_), Some(x)) => Some(x.geometry.private_word_base(x.bytes)?),
            _ => None,
        };
        let exchange_slot = match (scratch.is_some(), layout.exchange_slot) {
            (false, None) => None,
            (true, Some(var)) if var != 0 => Some(var),
            _ => return None,
        };
        let want_vote = exchange.is_some_and(|x| !x.rendezvous.is_empty() || !x.rendezvous_loops.is_empty());
        let exchange_vote = match (want_vote, layout.exchange_vote) {
            (false, None) => None,
            (true, Some(var)) if var != 0 => Some(var),
            _ => return None,
        };
        if let Some(ex) = exchange {
            let lowered_ifs = &plan.host().lowered_rendezvous;
            let lowered_loops = &plan.host().lowered_rendezvous_loops;
            if layout.rendezvous.len() != ex.rendezvous.len()
                || layout.rendezvous.len() != lowered_ifs.len()
                || layout.rendezvous_loops.len() != ex.rendezvous_loops.len()
                || layout.rendezvous_loops.len() != lowered_loops.len()
            {
                return None;
            }
            for (shape, lowered) in layout.rendezvous.iter().zip(lowered_ifs) {
                let want_after = match lowered.after_yes {
                    Some(ay) => Some(*labels.get(&ay)?),
                    None => None,
                };
                if shape.header != lowered.header
                    || shape.yes_entry != lowered.yes_entry
                    || shape.no_entry != lowered.no_entry
                    || shape.merge != lowered.merge
                    || shape.yes_blocks != lowered.yes_blocks
                    || shape.no_blocks != lowered.no_blocks
                    || shape.after_yes != want_after
                {
                    return None;
                }
            }
            for (shape, lowered) in layout.rendezvous_loops.iter().zip(lowered_loops) {
                if shape.header != lowered.header
                    || shape.continuing != lowered.continuing
                    || shape.merge != lowered.merge
                    || shape.blocks != lowered.blocks
                    || shape.breaks != lowered.breaks
                    || shape.merge_overrides != lowered.merge_overrides
                {
                    return None;
                }
            }
        } else if !layout.rendezvous.is_empty() || !layout.rendezvous_loops.is_empty() {
            return None;
        }
        let exit = match multi_wave_mesh(plan.module()) {
            false => None,
            true => {
                let exit = uniform_exit(plan.module())?;
                let at = schedule.blocks.iter().position(|b| b.block == exit)?;
                let end = schedule.blocks[..=at]
                    .iter()
                    .map(|b| b.steps.iter().filter(|s| s.action != Action::Compute).count())
                    .sum();
                Some((exit, end))
            }
        };
        let frame = match (&exit, plan.model() == WaveModel::Threads) {
            (None, _) => None,
            (Some(_), false) => Some(Frame::Entry { counts: false }),
            (Some(_), true) => Some(Frame::alone(plan.module())?),
        };
        if layout.thread_counts.is_some() != matches!(frame, Some(Frame::Alone { .. })) {
            return None;
        }
        let allocates = host.module.values.iter().any(|v| matches!(&v.op, Op::Io(io) if matches!(io.op, IoOp::GsAllocReq { .. })));
        let has_lowered_mesh_exports = host
            .module
            .values
            .iter()
            .any(|v| matches!(&v.op, Op::Io(io) if matches!(io.op, IoOp::Export { slot: Some(_), .. })));
        let need_val_ids = !host.lowered_serial_stores.is_empty()
            || !host.lowered_serial_atomics.is_empty()
            || has_lowered_mesh_exports;
        let val_ids: FxMap<ValueId, u32> = match need_val_ids {
            true => layout
                .values
                .iter()
                .filter_map(|&(l, v, id)| (l == Lanes::Native).then_some((v, id)))
                .collect(),
            false => FxMap::default(),
        };
        let recorded = match (pairs.is_some(), scratch.is_some(), exchange_vote.is_some()) {
            (true, _, _) => Recorded::All,
            (false, slot_math, vote) if slot_math || vote => Recorded::Exchange { slot_math },
            _ => Recorded::Nothing,
        };
        let paired = pairs.is_some();
        let want_lds_init = needs_lds_zero_init(plan);
        let lds_init = match (want_lds_init, layout.lds_zero_init) {
            (false, None) => None,
            (true, Some(z)) if z.var != 0 && z.merge != 0 => {
                let [wx, wy, wz] = plan.execution().physical?;
                let wg_size = wx.saturating_mul(wy).saturating_mul(wz);
                Some(LdsInit {
                    var: z.var,
                    merge: z.merge,
                    words: plan.module().lds_bytes / 4,
                    wg_size,
                    declared: false,
                    select_conds: FxSet::default(),
                    phase: LdsInitPhase::Entry,
                })
            }
            _ => return None,
        };
        let coherent = schedule.device_order.coherent;
        let views = match coherent.is_none() {
            true => None,
            false => Some(ViewCoherence::new(host, layout, &steps, coherent)?),
        };
        Some(Self {
            module: plan.module(),
            pairs,
            bound,
            defs: DefTable::with_bound(bound),
            recorded,
            addressing: FxMap::default(),
            function: None,
            function_labels: 0,
            block: Block::None,
            finished: false,
            steps,
            step_index,
            next_barrier,
            next_plain_barrier,
            device_order: &schedule.device_order,
            views,
            cursor: 0,
            claims: layout.guards.iter().peekable(),
            predicates_lowered: host.lowering_meta.predicates_lowered,
            already_guarded,
            branchless_d3,
            bindings: bindings.iter().peekable(),
            operands: OperandMap::default(),
            ungated: FxSet::default(),
            window: 0,
            open: None,
            loose: None,
            pending: None,
            expect_label: None,
            current: 0,
            order,
            labels,
            blocks,
            next_block: 0,
            segment: None,
            last_term: None,
            extra: false,
            targeted: FxSet::default(),
            merges: FxSet::default(),
            gathered: FxMap::default(),
            frame,
            exit,
            thread_counts: layout.thread_counts,
            counts_owed: layout.thread_counts.filter(|_| allocates).into_iter().flatten().collect(),
            lds_init,
            quad: (plan.module().stage == HwStage::Ps && plan.options().quad_mask).then_some(Quad::Test),
            frag_coord: FxSet::default(),
            insts: FxMap::default(),
            collective: FxMap::default(),
            redirects: Vec::new(),
            uses: if paired { UseTable::with_bound(bound) } else { UseTable::default() },
            robust_ssbo_loads: plan.options().robust_ssbo_loads,
            glsl: None,
            phi_blocks: FxMap::default(),
            loop_merges: FxMap::default(),
            conditions: FxMap::default(),
            ir_branches: FxMap::default(),
            observed: 0,
            failed: None,
            slots,
            scratch,
            scratch_declared: false,
            exchange_slot,
            exchange_slot_declared: false,
            ping_pong: PingPong::default(),
            publishes: ElectedPublishes::new(private_base),
            nested: Vec::new(),
            invocations: InvocationIndex::new(
                matches!(plan.model(), WaveModel::LanePairs | WaveModel::SplitExchange),
                plan.execution().effective.lanes().trailing_zeros(),
            ),
            exchange_vote,
            exchange_vote_declared: false,
            unread_vote: None,
            exchange_vote_zero_init: plan.route().zero_init_workgroup_memory && plan.host().vote_one_barrier(),
            constant_nulls: FxSet::default(),
            half_origin: &host.half_origin,
            lowered_serial_stores: &host.lowered_serial_stores,
            lowered_serial_atomics: &host.lowered_serial_atomics,
            has_lowered_mesh_exports,
            val_ids,
            elected_writes: FxMap::default(),
            elected_atomic_ptr: FxMap::default(),
            elected_cas: FxMap::default(),
            made_of: MadeOf::new(plan.module(), pairs, &host.half_origin, layout),
            arrays: FxMap::default(),
        })
    }

    pub(super) fn kind(&self, ty: u32) -> Option<Kind> {
        self.defs.get(ty).kind()
    }

    pub(super) fn value(&self, id: u32) -> Option<(u32, u32, Option<u64>)> {
        match self.defs.get(id) {
            Def::Value { ty, root, has_bits } => {
                Some((ty, root, if has_bits { self.defs.bits.get(&id).copied() } else { None }))
            }
            _ => None,
        }
    }

    /// Storage class a pointer value lives in.
    pub(super) fn storage(&self, pointer: u32) -> Option<u32> {
        match self.kind(self.value(pointer)?.0)? {
            Kind::Pointer { storage, .. } => Some(storage),
            _ => None,
        }
    }

    /// Register the instruction's result in the single id namespace; no id is ever defined twice.
    pub(super) fn define(&mut self, op: u16, args: &'a [u32]) -> bool {
        let Some((typed, result)) = shape(op) else {
            return false;
        };
        if !result {
            return true;
        }
        let (ty, id) = match (typed, args) {
            (true, [ty, id, ..]) => (Some(*ty), *id),
            (false, [id, ..]) => (None, *id),
            _ => return false,
        };
        if id == 0 || id >= self.bound || self.defs.contains_key(id) {
            return false;
        }
        if ty.is_some_and(|ty| self.kind(ty).is_none()) {
            return false;
        }
        let (def, bits) = match (op, ty) {
            (20, _) => (Def::TypeBool, None),
            (21, _) if args.get(1) == Some(&32) => (Def::TypeWord, None),
            (32, _) => match args {
                [_, storage, pointee]
                    if matches!(self.defs.get(*pointee), Def::Unset | Def::TypeBool | Def::TypeWord | Def::TypePointer { .. } | Def::TypeOther) =>
                {
                    (Def::TypePointer { storage: *storage, pointee: *pointee }, None)
                }
                _ => return false,
            },
            (19..=38 | 4472 | 5341, _) => (Def::TypeOther, None),
            (248, _) => (Def::Label, None),
            (54, _) => (Def::Function, None),
            (11, _) => {
                if self.glsl.is_none() && glsl_import(&args[1..]) {
                    self.glsl = Some(id);
                }
                (Def::Other, None)
            }
            (7 | 73, _) => (Def::Other, None),
            (83, Some(ty)) => match args.get(2).and_then(|s| self.value(*s)) {
                Some((source_ty, root, bits)) if source_ty == ty => {
                    (Def::Value { ty, root, has_bits: bits.is_some() }, bits)
                }
                _ => return false,
            },
            (400, Some(ty)) => match args.get(2).and_then(|s| self.value(*s)) {
                Some(_) => (Def::Value { ty, root: id, has_bits: false }, None),
                None => return false,
            },
            (124, Some(ty)) => {
                // A bitcast keeps its source's bit pattern; only scalar constants carry one.
                let bits = args.get(2).and_then(|s| self.value(*s)).and_then(|(_, _, b)| b);
                (Def::Value { ty, root: id, has_bits: bits.is_some() }, bits)
            }
            (_, Some(ty)) => {
                let bits = match (op, args) {
                    (41, _) => Some(1),
                    (42 | 46, _) => Some(0),
                    (43, [_, _, lo]) => Some(u64::from(*lo)),
                    (43, [_, _, lo, hi]) => Some(u64::from(*lo) | (u64::from(*hi) << 32)),
                    _ => None,
                };
                (Def::Value { ty, root: id, has_bits: bits.is_some() }, bits)
            }
            (_, None) => return false,
        };
        if op == 46 {
            self.constant_nulls.insert(id);
        }
        if (self.scratch.is_some() || self.exchange_vote.is_some() || self.lds_init.is_some())
            && let (28, &[_, element, length]) = (op, args)
        {
            self.arrays.insert(id, (element, length));
        }
        match self.recorded {
            Recorded::All => {
                record_operands(&mut self.addressing, &mut self.collective, self.recorded, op, id, args);
            }
            Recorded::Exchange { slot_math } => {
                let operands = args.get(2..).unwrap_or_default();
                if op == 65 {
                    if let Some(&base) = operands.first()
                        && (self.scratch.is_some_and(|(v, _)| v == base)
                            || self.exchange_vote == Some(base)
                            || self.addressing.contains_key(&base))
                    {
                        self.addressing.insert(id, (op, operands));
                    }
                } else if slot_math
                    && matches!(op, I_ADD | I_MUL | BITWISE_XOR)
                    && operands.iter().any(|o| self.ping_pong.loads.contains_key(o) || self.collective.contains_key(o))
                {
                    self.collective.insert(id, (op, operands));
                }
            }
            Recorded::Nothing => {}
        }
        self.defs.insert_def(id, def);
        if let Some(b) = bits {
            self.defs.bits.insert(id, b);
        }
        match self.gathered.remove(&id) {
            Some((owner, v, shared)) => op == 80 && args.len() == 6 && self.bind_operand(owner, Operand::Word(v, 0), id, shared),
            None => true,
        }
    }

    pub(super) fn facts(&self) -> WordFacts<'_> {
        WordFacts {
            defs: &self.defs,
            addressing: &self.addressing,
            collective: &self.collective,
            uses: &self.uses,
            robust_ssbo_loads: self.robust_ssbo_loads,
            glsl: self.glsl,
        }
    }

    /// Trace one emitted instruction; a mismatch names it and the innermost rule it broke.
    pub fn observe(&mut self, inst: &'a [u32], entry: Option<u32>) -> Result<(), TraceMismatch> {
        let instruction = self.observed;
        self.observed += 1;
        match self.check(TraceRule::Structure, |t| t.instruction(inst, entry)) {
            true => Ok(()),
            false => Err(TraceMismatch {
                instruction,
                opcode: inst[0] as u16,
                rule: self.failed.unwrap_or(TraceRule::Structure),
            }),
        }
    }

    /// Run rule `rule`: a failure keeps the innermost failed rule inside it, a success forgets failures it tolerated.
    pub(super) fn check(&mut self, rule: TraceRule, f: impl FnOnce(&mut Self) -> bool) -> bool {
        self.failed = None;
        let ok = f(self);
        self.failed = if ok { None } else { self.failed.or(Some(rule)) };
        ok
    }

    pub(super) fn instruction(&mut self, inst: &'a [u32], entry: Option<u32>) -> bool {
        let op = inst[0] as u16;
        let args = &inst[1..];
        if !self.check(TraceRule::Definition, |t| t.define(op, args)) {
            return false;
        }
        let Some(is_entry) = self.function else {
            self.made_of.declared(op, args);
            return self.check(TraceRule::ModuleLevel, |t| t.module_level(op, args, entry));
        };
        if is_entry && self.pairs.is_some() {
            record_uses(&mut self.uses, op, args);
            self.made_of.traced(op, args);
        }
        if module_only(op) || op == 54 || !self.check(TraceRule::Coherence, |t| t.relaxed_access(op, args, is_entry)) {
            return false;
        }
        if let Block::Merge(merge) = self.block {
            let follows = match merge {
                246 => matches!(op, 249 | 250),
                _ => matches!(op, 250 | 251),
            };
            if !follows {
                return false;
            }
            self.block = Block::Open {
                leading: false,
                first: false,
            };
        }
        match op {
            56 => return self.block == Block::None && self.check(TraceRule::FunctionEnd, |t| t.end_function(is_entry)),
            55 => return self.block == Block::None && self.function_labels == 0,
            248 => {
                if self.block != Block::None {
                    return false;
                }
                self.block = Block::Open {
                    leading: true,
                    first: self.function_labels == 0,
                };
                self.function_labels += 1;
                return !is_entry
                    || (self.check(TraceRule::BlockOrder, |t| t.label(args[0]))
                        && self.check(TraceRule::QuadPrologue, |t| t.quad_label(args[0]))
                        && self.check(TraceRule::LdsZeroInit, |t| t.lds_init_label(args[0])));
            }
            _ => {}
        }
        let Block::Open { leading, first } = self.block else {
            return false;
        };
        match op {
            245 if !leading => return false,
            59 if !(leading && first && args.get(2) == Some(&7)) => return false,
            59 | 245 | 8 | 317 => {}
            _ => {
                self.block = Block::Open {
                    leading: false,
                    first,
                }
            }
        }
        match (op, args) {
            (246, [merge, continuing, ..]) => {
                self.merges.extend([*merge, *continuing]);
                self.block = Block::Merge(op);
            }
            (247, [merge, ..]) => {
                self.merges.insert(*merge);
                self.block = Block::Merge(op);
            }
            (246 | 247, _) => return false,
            (249, [t]) => {
                self.targeted.insert(*t);
            }
            (250, [_, t, f, ..]) => self.targeted.extend([*t, *f]),
            (251, [_, default, rest @ ..]) if rest.len() % 2 == 0 => {
                self.targeted.insert(*default);
                self.targeted.extend(rest.iter().skip(1).step_by(2));
            }
            (249..=251, _) => return false,
            _ => {}
        }
        if terminator(op) {
            self.block = Block::None;
        }
        if !is_entry {
            return self.check(TraceRule::HelperEffect, |t| !t.effect(op, args) && !matches!(op, 224 | 225));
        }
        self.entry_instruction(inst)
    }

    pub(super) fn module_level(&mut self, op: u16, args: &[u32], entry: Option<u32>) -> bool {
        if !self.check(TraceRule::Coherence, |t| t.view_coherence(op, args)) {
            return false;
        }
        match op {
            54 => {
                let Some(&id) = args.get(1) else {
                    return false;
                };
                let is_entry = Some(id) == entry;
                if is_entry && self.finished {
                    return false;
                }
                self.function = Some(is_entry);
                self.function_labels = 0;
                self.block = Block::None;
                true
            }
            59 if self.scratch.is_some_and(|(var, _)| args.get(1) == Some(&var)) => {
                self.check(TraceRule::Exchange, |t| t.scratch_declaration(args))
            }
            59 if self.exchange_vote.is_some_and(|var| args.get(1) == Some(&var)) => {
                self.check(TraceRule::Exchange, |t| t.vote_declaration(args))
            }
            59 if self.lds_init.as_ref().is_some_and(|l| args.get(1) == Some(&l.var)) => {
                self.check(TraceRule::LdsZeroInit, |t| t.lds_declaration(args))
            }
            59 => args.get(2).is_some_and(|&s| s != 7),
            71 => {
                match args {
                    &[var, 11, 15] => {
                        self.frag_coord.insert(var);
                    }
                    &[var, 11, builtin] => self.invocations.decorated(var, builtin),
                    _ => {}
                }
                true
            }
            1 | 8 | 317 => true,
            _ => module_only(op),
        }
    }

    pub(super) fn end_function(&mut self, is_entry: bool) -> bool {
        self.function = None;
        if !is_entry {
            return self.function_labels > 0;
        }
        self.finished = true;
        self.close_segment()
            && self.open.is_none()
            && self.pending.is_none()
            && self.claims.peek().is_none()
            && self.bindings.peek().is_none()
            && self.next_block == self.order.len()
            && self.advance(self.steps.len())
            && self.ungated.is_empty()
            && self.gathered.is_empty()
            && matches!(self.frame, None | Some(Frame::Done))
            && self.counts_owed.is_empty()
            && self.lds_init.as_ref().is_none_or(|l| l.declared && l.phase == LdsInitPhase::Done)
            && matches!(self.quad, None | Some(Quad::Done))
            && (self.scratch.is_none() || self.scratch_declared)
            && (self.exchange_slot.is_none() || self.exchange_slot_declared)
            && (self.exchange_vote.is_none() || self.exchange_vote_declared)
            && self.unread_vote.is_none()
            && self.ping_pong.settled()
            && self.check_lowered_serials()
            && self.check_lowered_mesh_exports()
            && self.facts().zeroed_only(&self.redirects)
            && self.check(TraceRule::Coherence, |t| t.views.as_ref().is_none_or(ViewCoherence::all_loaded))
    }

    /// A visible write: stores, atomics, image writes, kills and mesh outputs outside Private/Function storage.
    pub(super) fn effect(&self, op: u16, args: &[u32]) -> bool {
        match (op, args) {
            (99 | 218..=221 | 252 | 4416 | 5295 | 5380, _) => true,
            (62, [p, _]) if self.thread_counts.is_some_and(|counts| counts.contains(p)) => true,
            _ => written_pointer(op, args).is_some_and(|p| !matches!(self.storage(p), Some(6 | 7))),
        }
    }

    pub fn complete(self) -> bool {
        self.finished && self.function.is_none()
    }
}
