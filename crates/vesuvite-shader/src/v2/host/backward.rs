//! Backward slices: which values decide how an invocation reaches a workgroup barrier, and which ones make an exported position.
use crate::v2::cfg::{Dominance, Terminator};
use crate::v2::ir::{DescriptorArm, ExportTarget, HostOp, ImageOp, IoOp, MaskOp, MemOp, MemSpace, Module, Op, Ty, ValueId};
use crate::v2::wave::barriers::is_barrier;

fn meets_the_workgroup(op: &Op) -> bool {
    is_barrier(op)
        || matches!(
            op,
            Op::Host(HostOp::WorkgroupBarrier { .. } | HostOp::VoteClear | HostOp::VotePublish { .. } | HostOp::VoteRead { .. })
        )
}

/// Per block, the branches that decide whether it runs once control reaches them; `None` when a reachable block never returns.
fn deciding_branches(m: &Module) -> Option<Vec<Vec<usize>>> {
    let (run, post) = (Dominance::forward(m), Dominance::post(m));
    let mut by = vec![Vec::new(); m.blocks.len()];
    for (b, block) in m.blocks.iter().enumerate().filter(|&(b, _)| run.reachable(b)) {
        let join = post.idom(b);
        if !post.reachable(b) {
            return None;
        }
        for e in block.terminator.edges() {
            let mut at = Some(e.to.0);
            while let Some(x) = at.filter(|&x| Some(x) != join && x < by.len()) {
                if by[x].last() == Some(&b) {
                    break;
                }
                by[x].push(b);
                at = post.idom(x);
            }
        }
    }
    Some(by)
}

/// Kinds of memory a value can pass through between a store and a later read; a kind is linked whole, without alias proofs.
const KINDS: usize = 5;
const LDS: u8 = 1;
const PRIVATE: u8 = 1 << 1;
const DEVICE: u8 = 1 << 2;
const EXCHANGE: u8 = 1 << 3;
const BROADCAST: u8 = 1 << 4;

/// What an op's result depends on besides its operands.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Runs {
    /// Nothing.
    Pure,
    /// Which invocations run its block, and how often.
    Block,
    /// Those, and the guest EXEC of its block, which is no operand.
    GuestExec,
    /// The invocations that run its block; it gives all of them one word, whatever each of its operands holds (`barrier_control`
    /// says when that is enough).
    SharedWord,
}

#[derive(Clone, Copy)]
struct Implicit {
    runs: Runs,
    /// Memory kinds read and written.
    reads: u8,
    writes: u8,
}

fn implicit(op: &Op) -> Implicit {
    let of = |runs, reads, writes| Implicit { runs, reads, writes };
    match op {
        Op::Mem(a) => {
            let kinds = match a.space {
                MemSpace::Lds => LDS,
                MemSpace::Private => PRIVATE,
                MemSpace::Flat => LDS | PRIVATE | DEVICE,
                MemSpace::CodeConst => 0,
                MemSpace::Buffer | MemSpace::Scalar | MemSpace::Global | MemSpace::Image | MemSpace::Gds => DEVICE,
            };
            match a.op {
                MemOp::Store | MemOp::Image(ImageOp::Store { .. }) => of(Runs::GuestExec, 0, kinds),
                MemOp::Atomic { .. } => of(Runs::GuestExec, kinds, kinds),
                MemOp::Load | MemOp::Image(_) | MemOp::Bvh => of(Runs::GuestExec, kinds, 0),
            }
        }
        Op::Io(_) | Op::Lane(..) | Op::Mask(MaskOp::Ballot, _) => of(Runs::GuestExec, 0, 0),
        Op::Host(h) => host_implicit(h),
        _ => of(Runs::Pure, 0, 0),
    }
}

/// A host op runs on whichever invocations its block does: lowering made the guest's EXEC an operand of those that want it.
fn host_implicit(op: &HostOp) -> Implicit {
    let of = |runs, reads, writes| Implicit { runs, reads, writes };
    match op {
        HostOp::SubgroupAny { .. }
        | HostOp::SubgroupAnyBool { .. }
        | HostOp::SubgroupBallot { .. }
        | HostOp::Elect
        | HostOp::BallotFindLsb { .. }
        | HostOp::BallotFindMsb { .. }
        | HostOp::SubgroupBroadcast { .. }
        | HostOp::SubgroupBroadcastFirst { .. }
        | HostOp::Shuffle { .. }
        | HostOp::PairBallot { .. }
        | HostOp::PairRead { .. }
        | HostOp::WorkgroupBarrier { .. }
        | HostOp::VoteClear
        | HostOp::VotePublish { .. }
        | HostOp::SubgroupIAdd { .. }
        | HostOp::SubgroupReduce { .. }
        | HostOp::LaneFetch { .. } => of(Runs::Block, 0, 0),
        // `HostModule::verify` ("vote read without workgroup barrier after publish") pins it behind every publish, so split
        // halves read the same word whatever they voted.
        HostOp::VoteRead { .. } => of(Runs::SharedWord, 0, 0),
        HostOp::ScratchStore { .. } => of(Runs::Block, 0, EXCHANGE),
        HostOp::ScratchLoad { .. } => of(Runs::Block, EXCHANGE, 0),
        HostOp::LeaderBroadcastStore { .. } => of(Runs::Block, 0, BROADCAST),
        HostOp::LeaderBroadcastLoad { .. } => of(Runs::Block, BROADCAST, 0),
        HostOp::LoopReport { .. } => of(Runs::Block, 0, DEVICE),
        HostOp::SubgroupLocalId
        | HostOp::LaneZero
        | HostOp::BoolLogic { .. }
        | HostOp::LaneExists { .. }
        | HostOp::SamplerHeapSlot { .. }
        | HostOp::BufferLen { .. }
        | HostOp::BindHandle { .. }
        | HostOp::ImageExtent { .. }
        | HostOp::ImageLevels { .. }
        | HostOp::Ftz32 { .. }
        | HostOp::FpSignMod { .. }
        | HostOp::Clamp01 { .. }
        | HostOp::FpHelper { .. }
        | HostOp::Dot2Helper { .. }
        | HostOp::LogicalIndex { .. }
        | HostOp::GuestLaneId { .. }
        | HostOp::LaneBit { .. }
        | HostOp::RecordCount { .. }
        | HostOp::SlotDesc { .. }
        | HostOp::PushWord { .. }
        | HostOp::HostBlockAddress { .. }
        | HostOp::TableWord { .. }
        | HostOp::HeapWord { .. } => of(Runs::Pure, 0, 0),
    }
}

/// A backward slice still to be followed.
struct Slice<'a> {
    m: &'a Module,
    within: Vec<bool>,
    seen: Vec<bool>,
    values: Vec<ValueId>,
    blocks: Vec<usize>,
}

impl Slice<'_> {
    fn block(&mut self, b: usize) {
        if self.seen.get(b) == Some(&false) {
            self.seen[b] = true;
            self.blocks.push(b);
        }
    }

    fn condition(&mut self, b: usize) {
        if let Terminator::If { condition: c, .. } | Terminator::Switch { selector: c, .. } = self.m.blocks[b].terminator {
            self.values.push(c);
        }
    }

    fn arm(&mut self, from: usize) {
        self.condition(from);
        self.block(from);
    }
}

/// Every value a barrier's execution depends on.
///
/// Under `vote_per_wave` both halves of a wave vote through one bit and a yes outweighs a no, so halves that vote apart lose
/// the no arm: there a `VoteRead` is followed to what was voted.
pub(super) fn barrier_control(m: &Module, vote_per_wave: bool) -> Vec<bool> {
    backward(m, vote_per_wave, |s, b, id| {
        if meets_the_workgroup(&s.m.values[id.index()].op) {
            s.block(b);
        }
    })
}

/// Every value an exported position or clip distance depends on, the choice of which lanes export it included.
pub(in crate::v2) fn position_slice(m: &Module) -> Vec<bool> {
    backward(m, true, |s, _, id| {
        if matches!(&s.m.values[id.index()].op, Op::Io(io) if matches!(io.op, IoOp::Export { target: ExportTarget::Pos(_), .. })) {
            s.values.push(id);
        }
    })
}

/// Every value the roots depend on: through operands, `implicit` inputs, the branches that pick a phi arm, and every store to
/// a kind of memory a value is read back from. Each value, block and memory kind is followed once. `root` sees every placed
/// value with its block. A module whose control cannot be followed is in the slice whole.
///
/// `votes`: follow a `VoteRead` to what was voted, not only to who votes.
fn backward(m: &Module, votes: bool, root: impl Fn(&mut Slice, usize, ValueId)) -> Vec<bool> {
    let Some(by) = deciding_branches(m) else { return vec![true; m.values.len()] };
    let mut s = Slice {
        m,
        within: vec![false; m.values.len()],
        seen: vec![false; m.blocks.len()],
        values: Vec::new(),
        blocks: Vec::new(),
    };
    let mut placed = vec![usize::MAX; m.values.len()];
    let mut stores: [Vec<ValueId>; KINDS] = Default::default();
    for (b, block) in m.blocks.iter().enumerate() {
        for &id in &block.instructions {
            placed[id.index()] = b;
            root(&mut s, b, id);
            let writes = implicit(&m.values[id.index()].op).writes;
            for (_, stores) in stores.iter_mut().enumerate().filter(|(k, _)| writes >> k & 1 == 1) {
                stores.push(id);
            }
        }
    }
    loop {
        if let Some(b) = s.blocks.pop() {
            by[b].iter().for_each(|&x| s.arm(x));
            continue;
        }
        let Some(v) = s.values.pop() else { return s.within };
        if std::mem::replace(&mut s.within[v.index()], true) {
            continue;
        }
        let value = &m.values[v.index()];
        let Implicit { runs, reads, .. } = implicit(&value.op);
        if runs != Runs::Pure
            && let Some(block) = m.blocks.get(placed[v.index()])
        {
            if runs == Runs::GuestExec {
                s.values.push(block.exec.0);
            }
            s.block(placed[v.index()]);
        }
        s.values.extend(value.guard.map(|g| g.0));
        if runs == Runs::SharedWord && !votes {
            continue;
        }
        if let Op::Loaded(e) = value.op {
            s.values.push(e.0);
        }
        for (_, stores) in stores.iter_mut().enumerate().filter(|(k, _)| reads >> k & 1 == 1) {
            s.values.append(stores);
        }
        value.op.for_each_operand(|x| {
            if m.values[x.index()].ty != Ty::Effect {
                s.values.push(x);
            }
        });
        match &value.op {
            Op::Phi(arms) => arms.iter().for_each(|(e, _)| s.arm(e.from.0)),
            Op::DescriptorPhi(arms) => {
                arms.iter().filter(|(_, a)| !matches!(a, DescriptorArm::Dead(_))).for_each(|(e, _)| s.arm(e.from.0));
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{barrier_control, position_slice};
    use crate::HwStage;
    use crate::v2::ir::{
        BARRIER_WORKGROUP_SEMANTICS, EffectId, ExportFormat, ExportTarget, HostField, HostOp, HostScope, Input, IoAccess, IoOp, Op, ExecMask, Ty, ValueId, Width,
    };
    use crate::v2::wave::build::*;

    /// Two halves that vote apart both run when each vote has its own bit, but the yes hides the no when their wave shares one.
    #[test]
    fn halves_must_vote_alike_only_where_their_wave_shares_a_bit() {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let word = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let take_yes = b.value(0, Ty::BOOL, cmp_eq(word, zero));
        let take_no = b.value(0, Ty::BOOL, cmp_lt(zero, word));
        let wait = |b: &mut Build| {
            let (scope, semantics) = (HostScope::Workgroup, BARRIER_WORKGROUP_SEMANTICS);
            b.effect(0, |after| Op::Host(HostOp::WorkgroupBarrier { after, slot: None, scope, semantics }))
        };
        let clear = b.value(0, Ty::U32, Op::Host(HostOp::VoteClear));
        wait(&mut b);
        let publish = b.value(0, Ty::U32, Op::Host(HostOp::VotePublish { clear, take_yes, take_no }));
        wait(&mut b);
        let voted = b.value(0, Ty::U32, Op::Host(HostOp::VoteRead { clear, publish }));
        let condition = b.value(0, Ty::BOOL, cmp_eq(voted, zero));
        let (sync, exit) = (b.block(), b.block());
        b.branch(0, condition, sync, exit);
        b.jump(sync, exit);
        b.effect_phi(sync);
        b.effect_phi(exit);
        b.effect(sync, barrier);
        b.close_effect_phis();
        b.m.verify().unwrap();
        let decides = |per_wave: bool, v: ValueId| barrier_control(&b.m, per_wave)[v.index()];
        for per_wave in [false, true] {
            assert!(decides(per_wave, voted));
            assert_eq!(decides(per_wave, word), per_wave);
        }
    }

    /// What a pick is picked by decides about a barrier behind it; a word every invocation shares brings nothing along.
    #[test]
    fn a_barrier_behind_a_pick_hangs_on_its_index() {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let index = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let other = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
        let base = b.value(0, Ty::U64, Op::Host(HostOp::HostBlockAddress { field: HostField::ViewHeap }));
        let word = b.value(0, Ty::U32, Op::Host(HostOp::HeapWord { base, index, word: 3 }));
        let table = b.value(0, Ty::U32, Op::Host(HostOp::TableWord { slot: 0, entry: 1, word: 3 }));
        let condition = b.value(0, Ty::BOOL, cmp_eq(word, table));
        let (sync, exit) = (b.block(), b.block());
        b.branch(0, condition, sync, exit);
        b.jump(sync, exit);
        b.effect_phi(sync);
        b.effect_phi(exit);
        b.effect(sync, barrier);
        b.close_effect_phis();
        b.m.verify().unwrap();
        let decides = barrier_control(&b.m, false);
        assert!([index, base, word, table, condition].iter().all(|v| decides[v.index()]));
        assert!(!decides[other.index()]);
    }

    fn export_to(target: ExportTarget, data: ValueId) -> impl FnOnce(EffectId) -> Op {
        move |after| {
            let op = IoOp::Export { target, format: ExportFormat::Full32, data: vec![data], channels: 1, done: true, valid_mask: false, slot: None };
            Op::Io(Box::new(IoAccess { after, op, lanes: ExecMask(ValueId(0)), guard: None }))
        }
    }

    #[test]
    fn the_position_slice_follows_shared_memory_and_the_branch_that_picks_a_value() {
        let mut b = Build::new(HwStage::Ms, Width::W64, Some([64, 1, 1]));
        b.m.lds_bytes = 64;
        let word = |b: &mut Build, sgpr: u8| b.value(0, Ty::U32, Op::Input(Input::UserSgpr(sgpr)));
        let [address, stored, bound, other, varying] = [0, 1, 2, 3, 4].map(|s| word(&mut b, s));
        b.effect(0, |after| lds_store(after, address, stored));
        b.effect(0, barrier);
        let load = b.effect(0, |after| lds_load(after, address));
        let shared = b.value(0, Ty::U32, Op::Loaded(EffectId(load)));
        let near = b.value(0, Ty::BOOL, cmp_lt(address, bound));
        let (arm, join) = (b.block(), b.block());
        b.branch(0, near, arm, join);
        b.jump(arm, join);
        let picked = b.phi(join, Ty::U32);
        b.set_phi(picked, vec![(edge_id(0, 1), shared), (edge_id(arm, 0), other)]);
        b.effect_phi(arm);
        b.effect_phi(join);
        b.effect(join, export_to(ExportTarget::Pos(0), picked));
        b.effect(join, export_to(ExportTarget::Param(0), varying));
        b.close_effect_phis();
        b.m.verify().unwrap();
        let slice = position_slice(&b.m);
        for v in [stored, address, shared, near, bound, other, picked] {
            assert!(slice[v.index()], "{v:?}");
        }
        assert!(!slice[varying.index()]);
    }

    #[test]
    fn clip_distances_are_in_the_position_slice_and_colours_are_not() {
        for (target, within) in [(ExportTarget::Pos(1), true), (ExportTarget::Param(0), false), (ExportTarget::Mrt(0), false)] {
            let mut b = Build::new(HwStage::Vs, Width::W64, None);
            let word = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
            b.effect(0, export_to(target, word));
            assert_eq!(position_slice(&b.m)[word.index()], within, "{target:?}");
        }
    }
}
