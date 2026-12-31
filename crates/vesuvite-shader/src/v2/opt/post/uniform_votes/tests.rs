use super::*;
use crate::v2::cfg::{BlockId, Edge};
use crate::v2::contracts::{ComputeLimits, TargetCaps, WaveLowering, WavePlan};
use crate::v2::host::{ChunkGeometry, HalfOrigin, ScratchBounds};
use crate::v2::ir::FxMap;
use crate::v2::wave::Wave;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::*;

static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

struct Split {
    b: Build,
    lane: ValueId,
    zero: ValueId,
    one: ValueId,
}

/// A two-barrier vote, decoded: the publish result and whether any lane voted yes.
struct Voted {
    found: ValueId,
    any: ValueId,
}

impl Split {
    fn new() -> Self {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        b.m.lds_bytes = 256;
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let one = b.value(0, Ty::U32, Op::Bits(1));
        Self { b, lane, zero, one }
    }

    fn below_one(&mut self, at: usize, x: ValueId) -> ValueId {
        self.b.value(at, Ty::BOOL, cmp_lt(x, self.one))
    }

    fn vote(&mut self, at: usize) -> Voted {
        let yes = self.below_one(at, self.lane);
        let no = self.b.value(at, Ty::BOOL, Op::Bits(0));
        let clear = self.b.value(at, Ty::U32, Op::Host(HostOp::VoteClear));
        self.wait(at);
        let publish = Op::Host(HostOp::VotePublish { clear, take_yes: yes, take_no: no });
        let found = self.b.value(at, Ty::U32, publish);
        self.wait(at);
        let word = self.b.value(at, Ty::U32, Op::Host(HostOp::VoteRead { clear, publish: found }));
        let bit = self.b.value(at, Ty::U32, Op::Int(IntOp::And, args(&[word, self.one])));
        let any = self.below_one(at, bit);
        Voted { found, any }
    }

    fn wait(&mut self, at: usize) {
        self.b.effect(at, |after| {
            let semantics = BARRIER_WORKGROUP_SEMANTICS;
            Op::Host(HostOp::WorkgroupBarrier { after, slot: None, scope: HostScope::Workgroup, semantics })
        });
    }

    fn block(&mut self) -> usize {
        let at = self.b.block();
        self.b.effect_phi(at);
        at
    }

    /// `if (condition) { <the returned block> }`, continuing in the second block returned.
    fn arm(&mut self, from: usize, condition: ValueId) -> (usize, usize) {
        let (arm, merge) = (self.block(), self.block());
        self.b.branch(from, condition, arm, merge);
        self.b.jump(arm, merge);
        (arm, merge)
    }

    fn host(mut self) -> HostModule {
        self.b.close_effect_phis();
        let host = HostModule {
            module: self.b.m,
            width: Width::W32,
            model: WaveModel::SplitExchange,
            physical: Some([64, 1, 1]),
            chunks: 2,
            converges: true,
            scratch: Some(ScratchBounds { geometry: ChunkGeometry::new(64, 32, 64).unwrap(), cap: 1024 }),
            lowered_rendezvous: Vec::new(),
            lowered_rendezvous_loops: Vec::new(),
            half_origin: Vec::<HalfOrigin>::new(),
            high_twin: FxMap::default(),
            lowered_serial_stores: Vec::new(),
            lowered_serial_atomics: Vec::new(),
            mem_meta: Default::default(),
            lowering_meta: Default::default(),
        };
        host.verify().unwrap();
        host
    }
}

fn edge(to: usize) -> Edge {
    Edge { to: BlockId(to), exec: ExecMask(ValueId(0)) }
}

fn split_plan() -> WavePlan {
    let (m, _) = colliding_lds_store(64, false, false);
    let compute = ComputeLimits::stage_limits(true, 32768, 1024, 1024, false, 16384, 128, 128);
    let target = TargetCaps { compute, ..caps(Width::W32, true) };
    WavePlan::seal(Wave.lower(m, options(target)).unwrap())
}

/// Runs the pass; the blocks whose branch it wrapped.
fn wrapped(host: &mut HostModule) -> Vec<usize> {
    wrapped_given(host, &NO_UNIFORMITY)
}

/// [`wrapped`], with the guest analysis `uniformity` over the first host values.
fn wrapped_given(host: &mut HostModule, uniformity: &Uniformity) -> Vec<usize> {
    let plan = split_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, uniformity, uniformity.value.len());
    let condition = |host: &HostModule, b: usize| match host.module.blocks[b].terminator {
        Terminator::If { condition, .. } => Some(condition),
        _ => None,
    };
    let blocks = host.module.blocks.len();
    let before: Vec<_> = (0..blocks).map(|b| condition(host, b)).collect();
    let dom = Dominance::forward(&host.module);
    let remap = run_with_dom(host, &ctx, &dom);
    assert_eq!(remap.new_len(), host.module.values.len());
    host.verify().unwrap();
    let mut out = Vec::new();
    for (b, before) in before.into_iter().enumerate() {
        let after = condition(host, b);
        if after != before {
            let any = after.unwrap();
            let Op::Host(HostOp::SubgroupAnyBool { pred }) = host.module.values[any.index()].op else { panic!() };
            assert_eq!(Some(pred), before);
            assert_eq!(host.module.blocks[b].instructions.last(), Some(&any), "the branch's own block evaluates the vote");
            out.push(b);
        }
    }
    out
}

#[test]
fn only_the_branch_reads_the_vote() {
    let mut s = Split::new();
    let v = s.vote(0);
    let (arm, merge) = s.arm(0, v.any);
    let picked = s.b.value(merge, Ty::U32, Op::Select { condition: v.any, yes: s.lane, no: s.zero });
    let (lane, zero) = (s.lane, s.zero);
    s.b.effect(arm, |a| lds_store(a, zero, zero));
    s.b.effect(merge, |a| lds_store(a, lane, picked));
    let mut host = s.host();
    let old = host.module.values.clone();
    assert_eq!(wrapped(&mut host), [0]);
    assert_eq!(host.module.values[..old.len()], old[..], "every use but the branch keeps the condition itself");
}

#[test]
fn a_condition_some_lanes_find_different_is_left_alone() {
    let mut s = Split::new();
    let v = s.vote(0);
    let mine = s.below_one(0, s.lane);
    let both = s.b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: v.any, rhs: Some(mine) }));
    let (_, next) = s.arm(0, both);
    // What a publish found depends on which lanes ran before it.
    let raced = s.below_one(next, v.found);
    s.arm(next, raced);
    assert_eq!(wrapped(&mut s.host()), [0usize; 0]);
}

#[test]
fn a_condition_the_driver_already_takes_for_uniform_is_left_alone() {
    let mut s = Split::new();
    let mine = s.below_one(0, s.lane);
    let any = s.b.value(0, Ty::BOOL, Op::Host(HostOp::SubgroupAnyBool { pred: mine }));
    let (_, next) = s.arm(0, any);
    let group = s.b.value(next, Ty::U32, Op::Sys(SysValue::WorkgroupId(0)));
    let first = s.below_one(next, group);
    s.arm(next, first);
    assert_eq!(wrapped(&mut s.host()), [0usize; 0]);
}

#[test]
fn a_vote_beside_a_record_word_is_still_asked_unless_the_lanes_pick_apart() {
    use crate::v2::ir::HostField;
    for (shared, blocks) in [(true, vec![0]), (false, vec![])] {
        let mut s = Split::new();
        let v = s.vote(0);
        let base = s.b.value(0, Ty::U64, Op::Host(HostOp::HostBlockAddress { field: HostField::ViewHeap }));
        let steady = s.b.value(0, Ty::U32, Op::Host(HostOp::TableWord { slot: 0, entry: 1, word: 4 }));
        let index = if shared { steady } else { s.lane };
        let word = s.b.value(0, Ty::U32, Op::Host(HostOp::HeapWord { base, index, word: 3 }));
        let small = s.below_one(0, word);
        let both = s.b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: v.any, rhs: Some(small) }));
        s.arm(0, both);
        assert_eq!(wrapped(&mut s.host()), blocks);
    }
}

#[test]
fn a_branch_some_waiting_lanes_miss_is_left_alone() {
    let mut s = Split::new();
    let v = s.vote(0);
    let mine = s.below_one(0, s.lane);
    let (arm, outer) = s.arm(0, mine);
    let (_, inner) = s.arm(arm, v.any);
    s.b.jump(inner, outer);
    let (nested, last) = s.arm(outer, v.any);
    let (_, inner) = s.arm(nested, v.any);
    s.b.jump(inner, last);
    assert_eq!(wrapped(&mut s.host()), [outer, nested], "the arm of a branch every lane takes alike still holds them all");
}

#[test]
fn a_vote_read_before_a_loop_is_asked_after_it_but_not_inside() {
    let mut s = Split::new();
    let v = s.vote(0);
    let (head, stay, cont, brk, merge) = (s.block(), s.block(), s.block(), s.block(), s.block());
    s.b.jump(0, head);
    s.b.jump(head, stay);
    let (_, latch) = s.arm(stay, v.any);
    // Each lane leaves on its own pass.
    let mine = s.below_one(latch, s.lane);
    s.b.branch(latch, mine, cont, brk);
    s.b.m.blocks[brk].terminator = Terminator::Break(edge(merge));
    s.b.m.blocks[cont].terminator = Terminator::Continue(edge(head));
    s.arm(merge, v.any);
    assert_eq!(wrapped(&mut s.host()), [merge]);
}

#[test]
fn a_loops_last_vote_is_not_one_word_after_it() {
    let mut s = Split::new();
    let (head, cont, brk, merge) = (s.block(), s.block(), s.block(), s.block());
    s.b.jump(0, head);
    let v = s.vote(head);
    s.b.branch(head, v.any, cont, brk);
    s.b.m.blocks[brk].terminator = Terminator::Break(edge(merge));
    s.b.m.blocks[cont].terminator = Terminator::Continue(edge(head));
    s.arm(merge, v.any);
    assert_eq!(wrapped(&mut s.host()), [head]);
}

#[test]
fn a_host_that_does_not_reconverge_gets_no_vote() {
    let mut s = Split::new();
    let v = s.vote(0);
    s.arm(0, v.any);
    let mut host = s.host();
    host.converges = false;
    assert_eq!(wrapped(&mut host), [0usize; 0]);
}

/// Whether the pass asks a vote on a branch of `condition(split, vote)`.
fn asks(condition: impl FnOnce(&mut Split, Voted) -> ValueId) -> bool {
    let mut s = Split::new();
    let v = s.vote(0);
    let c = condition(&mut s, v);
    s.arm(0, c);
    !wrapped(&mut s.host()).is_empty()
}

impl Split {
    fn and(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs, rhs: Some(rhs) }))
    }

    /// The same mask word in every lane, naming only some of them.
    fn some_lanes(&mut self) -> ValueId {
        let mine = self.below_one(0, self.lane);
        self.b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[mine])))
    }

    fn guard(&mut self, v: ValueId, mask: ValueId) {
        self.b.m.values[v.index()].guard = Some(ExecMask(mask));
    }
}

#[test]
fn a_guarded_value_is_zero_in_the_lanes_left_out() {
    for (derived, guarded) in [(false, false), (false, true), (true, false), (true, true)] {
        let asked = asks(|s, v| {
            let mask = s.some_lanes();
            let x = if derived { s.b.value(0, Ty::BOOL, Op::Bitcast(v.any)) } else { s.b.value(0, Ty::BOOL, Op::Bits(1)) };
            if guarded {
                s.guard(x, mask);
            }
            s.and(v.any, x)
        });
        assert_eq!(asked, !guarded, "derived={derived}");
    }
}

#[test]
fn a_guard_outweighs_the_guest_analysis() {
    for guarded in [false, true] {
        let mut s = Split::new();
        let v = s.vote(0);
        let mask = s.some_lanes();
        let x = s.b.value(0, Ty::BOOL, Op::Bitcast(v.any));
        let c = s.and(v.any, x);
        if guarded {
            s.guard(x, mask);
        }
        s.arm(0, c);
        let mut host = s.host();
        let mut uniformity = Uniformity { value: vec![false; host.module.values.len()], block: Vec::new() };
        uniformity.value[x.index()] = true;
        assert_eq!(wrapped_given(&mut host, &uniformity).is_empty(), guarded);
    }
}

#[test]
fn a_code_constant_is_zero_in_the_lanes_its_load_leaves_out() {
    for every_lane in [false, true] {
        let asked = asks(|s, v| {
            let lanes = if every_lane { ValueId(0) } else { s.some_lanes() };
            let zero = s.zero;
            let load = s.b.effect(0, |after| {
                let Op::Mem(mut a) = lds_load(after, zero) else { unreachable!() };
                a.space = MemSpace::CodeConst;
                a.address = Address::Offset { index: None, offset: Some(zero), soffset: None, constant: 0 };
                a.lanes = ExecMask(lanes);
                Op::Mem(a)
            });
            let word = s.b.value(0, Ty::U32, Op::Loaded(EffectId(load)));
            let set = s.below_one(0, word);
            s.and(v.any, set)
        });
        assert_eq!(asked, every_lane);
    }
}

#[test]
fn a_word_moved_between_lanes_may_be_undefined_in_some() {
    assert!(asks(|s, v| s.and(v.any, v.any)));
    let host = |op: fn(ValueId, ValueId) -> HostOp| asks(|s, v| {
        let moved = s.b.value(0, Ty::BOOL, Op::Host(op(v.any, s.one)));
        s.and(v.any, moved)
    });
    for kind in [ShuffleKind::Up, ShuffleKind::Down, ShuffleKind::Xor, ShuffleKind::Idx] {
        let asked = asks(|s, v| s.b.value(0, Ty::BOOL, Op::Host(HostOp::Shuffle { kind, value: v.any, lane: s.one })));
        assert!(!asked, "{kind:?}");
    }
    assert!(!host(|value, lane| HostOp::SubgroupBroadcast { value, lane }));
    assert!(host(|value, _| HostOp::SubgroupBroadcastFirst { value }));
    assert!(!asks(|s, v| {
        let bit = s.b.value(0, Ty::U32, Op::Select { condition: v.any, yes: s.one, no: s.zero });
        let read = s.b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[bit, s.one])));
        s.below_one(0, read)
    }));
}

#[test]
fn the_first_lane_of_an_empty_ballot_is_undefined() {
    assert!(!asks(|s, v| {
        let ballot = s.b.value(0, Ty::V(Scalar::U32, 4), Op::Host(HostOp::SubgroupBallot { pred: v.any }));
        let first = s.b.value(0, Ty::U32, Op::Host(HostOp::BallotFindLsb { ballot }));
        let set = s.below_one(0, first);
        s.and(v.any, set)
    }));
}

#[test]
fn a_scratch_word_with_a_writer_each_lane_picks_is_not_one_word() {
    for one_writer in [false, true] {
        let mut s = Split::new();
        let lane = if one_writer { s.one } else { s.lane };
        let kind = ScratchStoreKind::LaneScalar { src: s.lane, lane, dwords: 1 };
        let store = s.b.value(0, Ty::U32, Op::Host(HostOp::ScratchStore { site: 0, slot: 0, kind }));
        s.b.effect(0, |after| {
            let semantics = BARRIER_WORKGROUP_SEMANTICS;
            Op::Host(HostOp::WorkgroupBarrier { after, slot: Some(store), scope: HostScope::Workgroup, semantics })
        });
        let kind = ScratchLoadKind::LaneScalar { dwords: 1 };
        let word = s.b.value(0, Ty::U32, Op::Host(HostOp::ScratchLoad { site: 0, slot: store, kind }));
        let set = s.below_one(0, word);
        s.arm(0, set);
        assert_eq!(wrapped(&mut s.host()).is_empty(), !one_writer);
    }
}
