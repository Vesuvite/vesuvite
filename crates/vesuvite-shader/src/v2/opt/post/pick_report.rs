//! The check of view heap picks (`V2Options::check_picks`): each access of a picked view counts where its place lies behind the
//! title's view pool, and each program that picks says that it ran (`vesuvite_gpu_abi::pick_report`).
//!
//! Runs after `lower_predicates`: there an access names its lanes by its guard alone, and its view by the record word it was read
//! from. A view of which only a fact is read, with no access, is not counted.
use super::{PostCtx, alloc_value};
use crate::v2::contracts::{Phase, V2Error, refuse_in_pass};
use crate::v2::host::{DescFlags, HostModule, HostRemap, MemEmitPlan, SliceOwner};
use crate::v2::ir::{
    Address, Args, AtomicOp, BoolOp, CmpOp, EffectId, ExecMask, FxMap, FxSet, HostOp, IntOp, MemAccess, MemFlags, MemOp, MemSpace, Op, Ty,
    UseSite, Value, ValueId,
};
use crate::v2::pass::PassSpec;
use vesuvite_gpu_abi::interface::NULL_PLACE;
use vesuvite_gpu_abi::pick_report;
use vesuvite_gpu_abi::view_record::LOOP_REPORT_SLOT;

pub(in crate::v2) const SPEC: PassSpec = PassSpec::required("post::pick_report", Phase::Wave);

pub(super) fn wanted(ctx: &PostCtx<'_>) -> bool {
    ctx.options.is_some_and(|o| o.check_picks)
}

pub(super) fn run(host: &mut HostModule, ctx: &PostCtx<'_>) -> Result<HostRemap, V2Error> {
    let (values, blocks) = (host.module.values.len(), host.module.blocks.len());
    if !host.lowering_meta.predicates_lowered {
        return Err(refuse_in_pass(Phase::Wave, SPEC.name, "an access without its lanes"));
    }
    let sites = sites(host);
    let places = Places::of(host, &sites);
    let sites: Vec<Site> = sites.into_iter().filter(|site| places.picks.contains(&site.view)).collect();
    if !sites.is_empty() {
        Report::new(host, places)?.write(&sites, ctx.program);
        host.note_buffer_writes();
    }
    Ok(HostRemap::grown(values, host.module.values.len(), blocks, blocks))
}

/// An access of a view by its slot or handle `view`.
struct Site {
    access: ValueId,
    view: ValueId,
    after: EffectId,
    guard: Option<ValueId>,
}

fn sites(host: &HostModule) -> Vec<Site> {
    let mut out = Vec::new();
    for b in &host.module.blocks {
        for &access in &b.instructions {
            let Op::Mem(a) = &host.module.values[access.index()].op else { continue };
            let view = match a.address {
                Address::BufferSlot { slot, .. } => Some(slot),
                _ => a.descriptor,
            };
            out.extend(view.map(|view| Site { access, view, after: a.after, guard: a.guard }));
        }
    }
    out
}

/// What a slot, a handle or a word of a record is made of.
fn sources(host: &HostModule, v: ValueId) -> Vec<ValueId> {
    match &host.module.values[v.index()].op {
        Op::Host(HostOp::BindHandle { slot, .. } | HostOp::SlotDesc { slot, .. }) => vec![*slot],
        // Slot, twin and start are cut from the record's word by a constant.
        Op::Int(IntOp::And | IntOp::Add | IntOp::Lshr, args) => args.as_slice().to_vec(),
        Op::Select { yes, no, .. } => vec![*yes, *no],
        Op::Phi(arms) => arms.iter().map(|&(_, arm)| arm).collect(),
        _ => Vec::new(),
    }
}

/// The places views were picked at.
struct Places {
    /// Everything a view of a site is made of, in the order it was found.
    all: Vec<ValueId>,
    /// Those of them a pick goes into.
    picks: FxSet<ValueId>,
}

impl Places {
    fn of(host: &HostModule, sites: &[Site]) -> Self {
        let (mut all, mut seen) = (Vec::new(), FxSet::default());
        let mut readers: FxMap<ValueId, Vec<ValueId>> = FxMap::default();
        let mut work: Vec<ValueId> = sites.iter().map(|site| site.view).collect();
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            all.push(v);
            for from in sources(host, v) {
                readers.entry(from).or_default().push(v);
                work.push(from);
            }
        }
        let mut picks = FxSet::default();
        work.extend(all.iter().copied().filter(|v| matches!(host.module.values[v.index()].op, Op::Host(HostOp::HeapWord { .. }))));
        while let Some(v) = work.pop() {
            if picks.insert(v) {
                work.extend(readers.get(&v).into_iter().flatten());
            }
        }
        Self { all, picks }
    }
}

struct Report<'h> {
    host: &'h mut HostModule,
    places: Places,
    exec: ValueId,
    start: ValueId,
    /// Placed behind the entry's first effect.
    constants: Vec<(u32, ValueId)>,
    /// By a slot, handle or word: the place it was picked at, 0 where it was not.
    index: FxMap<ValueId, ValueId>,
    before: FxMap<ValueId, Vec<ValueId>>,
    after: FxMap<ValueId, Vec<ValueId>>,
}

impl<'h> Report<'h> {
    fn new(host: &'h mut HostModule, places: Places) -> Result<Self, V2Error> {
        let entry = &host.module.blocks[host.module.entry.0].instructions;
        let find = |is: fn(&Op) -> bool| entry.iter().copied().find(|v| is(&host.module.values[v.index()].op));
        let refused = || refuse_in_pass(Phase::Wave, SPEC.name, "an entry without its lanes or its first effect");
        let exec = find(|op| matches!(op, Op::EntryExec)).ok_or_else(refused)?;
        let start = find(|op| matches!(op, Op::EntryEffect)).ok_or_else(refused)?;
        let mut report = Self { host, places, exec, start, constants: Vec::new(), index: FxMap::default(), before: FxMap::default(), after: FxMap::default() };
        report.follow()?;
        Ok(report)
    }

    fn write(mut self, sites: &[Site], program: u64) {
        let first = pick_report::AT + pick_report::entry(program) * pick_report::WORDS;
        for site in sites {
            self.count(site, first);
        }
        self.mark(program, first);
        self.place();
    }

    fn new_value(&mut self, ty: Ty, op: Op, owner: SliceOwner) -> ValueId {
        alloc_value(self.host, Value { offset: 0, ty, op, guard: None }, owner)
    }

    fn constant(&mut self, k: u32) -> ValueId {
        if let Some(&(_, made)) = self.constants.iter().find(|(of, _)| *of == k) {
            return made;
        }
        let made = self.new_value(Ty::U32, Op::Bits(k.into()), SliceOwner::Shared);
        self.constants.push((k, made));
        made
    }

    fn owner(&self, v: ValueId) -> SliceOwner {
        self.host.origin_of(v).map_or(SliceOwner::Shared, |o| o.owner)
    }

    fn literal(&self, v: ValueId) -> Option<u64> {
        match self.host.module.values[v.index()].op {
            Op::Bits(k) => Some(k),
            _ => None,
        }
    }

    /// Finds the place behind every pick, and joins places as the views they belong to are joined.
    fn follow(&mut self) -> Result<(), V2Error> {
        let none = self.constant(0);
        let picked: Vec<ValueId> = self.places.all.iter().copied().filter(|v| self.places.picks.contains(v)).collect();
        let mut joins = Vec::new();
        for &v in &picked {
            let index = match self.host.module.values[v.index()].op.clone() {
                Op::Host(HostOp::HeapWord { index, .. }) => match self.host.module.values[index.index()].op {
                    // Behind the check that sends places outside the heap to the null record stands what the shader asked for.
                    Op::Select { yes, no, .. } if self.literal(no) == Some(NULL_PLACE.into()) => yes,
                    _ => index,
                },
                op @ (Op::Select { .. } | Op::Phi(_)) => {
                    let made = self.new_value(Ty::U32, op, self.owner(v));
                    self.after.entry(v).or_default().push(made);
                    joins.push(made);
                    made
                }
                _ => continue,
            };
            self.index.insert(v, index);
        }
        for &v in &picked {
            if !self.index.contains_key(&v) {
                let index = self.through(v)?;
                self.index.insert(v, index);
            }
        }
        for join in joins {
            let mut op = self.host.module.values[join.index()].op.clone();
            let place = |v: ValueId| self.index.get(&v).copied().unwrap_or(none);
            match &mut op {
                Op::Select { yes, no, .. } => (*yes, *no) = (place(*yes), place(*no)),
                Op::Phi(arms) => arms.iter_mut().for_each(|(_, arm)| *arm = place(*arm)),
                _ => {}
            }
            self.host.module.values[join.index()].op = op;
        }
        Ok(())
    }

    /// The place of the one pick or join that `v` is cut from.
    fn through(&self, v: ValueId) -> Result<ValueId, V2Error> {
        let (mut at, mut steps) = (v, 0..self.host.module.values.len());
        loop {
            if let Some(&index) = self.index.get(&at) {
                return Ok(index);
            }
            let from = sources(self.host, at).into_iter().find(|from| self.places.picks.contains(from));
            let from = from.filter(|_| steps.next().is_some());
            at = from.ok_or_else(|| refuse_in_pass(Phase::Wave, SPEC.name, "a picked view that no pick goes into"))?;
        }
    }

    /// Counts the lanes of an access whose view was picked behind the pool, and keeps their last place.
    fn count(&mut self, &Site { access, view, after, guard: own }: &Site, first: u32) {
        let (owner, index) = (self.owner(access), self.index[&view]);
        let (last_inside, one) = (self.constant(pick_report::FIRST_PAST - 1), self.constant(1));
        let below = IntOp::Cmp { op: CmpOp::Lt, signed: false };
        let mut guard = self.new_value(Ty::BOOL, Op::Int(below, Args::new(&[last_inside, index])), owner);
        let mut made = vec![guard];
        if let Some(own) = own {
            guard = self.new_value(Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: own, rhs: Some(guard) }), owner);
            made.push(guard);
        }
        let add = MemOp::Atomic { op: AtomicOp::Add, returns: false };
        let times = self.access(after, add, first + pick_report::TIMES, one, Some(guard), owner);
        let last = self.access(EffectId(times), MemOp::Store, first + pick_report::LAST, index, Some(guard), owner);
        made.extend([times, last]);
        self.before.insert(access, made);
        if let Op::Mem(a) = &mut self.host.module.values[access.index()].op {
            a.after = EffectId(last);
        }
    }

    /// Says that the program ran, before everything else it does.
    fn mark(&mut self, program: u64, first: u32) {
        let [high, low] = [(program >> 32) as u32, program as u32].map(|half| self.constant(half));
        let at = first + pick_report::HASH;
        let own = self.access(EffectId(self.start), MemOp::Store, at, high, None, SliceOwner::Shared);
        let last = self.access(EffectId(own), MemOp::Store, at + 1, low, None, SliceOwner::Shared);
        let start = self.start;
        self.host.module.for_each_use_mut(|site, v| {
            if *v == start && !matches!(site, UseSite::Operand(user, _) if user == own) {
                *v = last;
            }
        });
        self.after.insert(start, vec![own, last]);
    }

    fn access(&mut self, after: EffectId, op: MemOp, dword: u32, data: ValueId, guard: Option<ValueId>, owner: SliceOwner) -> ValueId {
        let (slot, byte) = (self.constant(LOOP_REPORT_SLOT), self.constant(4 * dword));
        self.host.mem_meta.desc_flags[slot.index()].insert(DescFlags::UNIFORM_SLOT);
        let access = MemAccess {
            after,
            op,
            space: MemSpace::Buffer,
            descriptor: None,
            sampler: None,
            address: Address::BufferSlot { slot, byte },
            data: Args::new(&[data]),
            result: None,
            format: None,
            dmask: 0,
            flags: MemFlags::default(),
            lanes: ExecMask(self.exec),
            guard,
            view: None,
        };
        let made = self.new_value(Ty::Effect, Op::Mem(Box::new(access)), owner);
        self.host.mem_meta.mem_plan.insert(made, MemEmitPlan::default());
        made
    }

    /// Puts everything made into its block. What stands behind a phi is a phi.
    fn place(self) {
        // Every report names its lanes by the entry's, which may stand anywhere in the entry block. It reads nothing, so it can go
        // to the front, before the first effect and the marks behind that.
        let entry = &mut self.host.module.blocks[self.host.module.entry.0].instructions;
        if let Some(at) = entry.iter().position(|&v| v == self.exec) {
            entry[..=at].rotate_right(1);
        }
        for block in &mut self.host.module.blocks {
            let old = std::mem::take(&mut block.instructions);
            for v in old {
                block.instructions.extend(self.before.get(&v).into_iter().flatten());
                block.instructions.push(v);
                if v == self.start {
                    block.instructions.extend(self.constants.iter().map(|&(_, made)| made));
                }
                block.instructions.extend(self.after.get(&v).into_iter().flatten());
            }
        }
    }
}
