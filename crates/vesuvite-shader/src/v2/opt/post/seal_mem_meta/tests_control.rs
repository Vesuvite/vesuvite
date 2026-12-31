use super::tests_early::*;
use super::tests_unsynced::*;
use crate::v2::host::RelaxedView;
use crate::v2::ir::{
    Address, BARRIER_WORKGROUP_SEMANTICS, ExecMask, HostScope, IntOp, MaskOp, ScratchLoadKind, ScratchStoreKind,
};
use crate::v2::wave::build::*;

fn is_zero(f: &mut Fixture, block: usize, x: ValueId) -> ValueId {
    let zero = f.zero;
    f.b.value(block, Ty::BOOL, cmp_eq(x, zero))
}

/// `if (condition) barrier;` after `block`.
fn decide(f: &mut Fixture, block: usize, condition: ValueId) {
    let (sync, exit) = (f.b.block(), f.b.block());
    f.b.branch(block, condition, sync, exit);
    f.b.jump(sync, exit);
    f.b.effect_phi(sync);
    f.b.effect_phi(exit);
    f.barrier(sync);
}

fn wait(f: &mut Fixture, slot: Option<ValueId>) -> ValueId {
    f.b.effect(0, |after| {
        let semantics = BARRIER_WORKGROUP_SEMANTICS;
        Op::Host(HostOp::WorkgroupBarrier { after, slot, scope: HostScope::Workgroup, semantics })
    })
}

/// Whether an unsynced word still reads a plain view when `route` turns it into the condition of a barrier.
fn plain_after(mut f: Fixture, route: impl FnOnce(&mut Fixture, ValueId) -> (usize, ValueId)) -> bool {
    f.event(0, Event::Store);
    let load = unsynced(&mut f, 0);
    let word = f.b.value(0, Ty::U32, Op::Loaded(EffectId(load)));
    let (block, condition) = route(&mut f, word);
    decide(&mut f, block, condition);
    match view(&f.seal(), load) {
        Some(RelaxedView::Unsynced) => true,
        None => false,
        other => panic!("{other:?}"),
    }
}

fn private(op: Op) -> Op {
    let Op::Mem(mut a) = op else { unreachable!() };
    a.space = MemSpace::Private;
    a.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
    Op::Mem(a)
}

#[test]
fn a_word_stored_and_loaded_back_still_decides() {
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Kept {
        Lds,
        LdsAddress,
        Private,
        Device,
        /// Stored to LDS, while the barrier reads private memory.
        Elsewhere,
    }
    for kept in [Kept::Lds, Kept::LdsAddress, Kept::Private, Kept::Device, Kept::Elsewhere] {
        let plain = plain_after(Fixture::new(), |f, word| {
            let (zero, uav) = (f.zero, f.uav);
            f.b.m.private_words = 4;
            f.b.effect(0, |a| match kept {
                Kept::Lds | Kept::Elsewhere => lds_store(a, zero, word),
                Kept::LdsAddress => lds_store(a, word, zero),
                Kept::Private => private(lds_store(a, zero, word)),
                Kept::Device => super::tests::buf_store(a, uav, MemSpace::Buffer, Some(zero), word),
            });
            let back = match kept {
                Kept::Lds | Kept::LdsAddress => f.b.effect(0, |a| lds_load(a, zero)),
                Kept::Private | Kept::Elsewhere => f.b.effect(0, |a| private(lds_load(a, zero))),
                Kept::Device => f.event(0, Event::PlainUavLoad),
            };
            let back = f.b.value(0, Ty::U32, Op::Loaded(EffectId(back)));
            (0, is_zero(f, 0, back))
        });
        assert_eq!(plain, kept == Kept::Elsewhere, "{kept:?}");
    }
}

#[test]
fn a_word_exchanged_between_the_halves_still_decides() {
    for reads_word in [true, false] {
        for lane in [false, true] {
            let plain = plain_after(Fixture::split(), |f, word| {
                let zero = f.zero;
                let (src, lane) = match (reads_word, lane) {
                    (true, false) => (word, zero),
                    (true, true) => (zero, word),
                    (false, _) => (zero, zero),
                };
                let kind = ScratchStoreKind::LaneScalar { src, lane, dwords: 1 };
                let store = f.b.value(0, Ty::U32, Op::Host(HostOp::ScratchStore { site: 0, slot: 0, kind }));
                wait(f, Some(store));
                let kind = ScratchLoadKind::LaneScalar { dwords: 1 };
                let back = f.b.value(0, Ty::U32, Op::Host(HostOp::ScratchLoad { site: 0, slot: store, kind }));
                (0, is_zero(f, 0, back))
            });
            assert_eq!(plain, !reads_word, "lane {lane}");
        }
    }
}

#[test]
fn a_word_the_leader_broadcasts_still_decides() {
    for reads_word in [true, false] {
        let plain = plain_after(Fixture::new(), |f, word| {
            let value = if reads_word { word } else { f.zero };
            f.b.effect(0, |after| Op::Host(HostOp::LeaderBroadcastStore { after, slot: 0, value }));
            let after = EffectId(wait(f, None));
            let back = f.b.value(0, Ty::U32, Op::Host(HostOp::LeaderBroadcastLoad { after, slot: 0 }));
            (0, is_zero(f, 0, back))
        });
        assert_eq!(plain, !reads_word);
    }
}

/// `ReadFirst` names no mask: which lane it reads comes from the EXEC of its block.
#[test]
fn the_exec_a_read_first_lane_runs_under_still_decides() {
    for under_word in [true, false] {
        let plain = plain_after(Fixture::new(), |f, word| {
            let zero = f.zero;
            let some = is_zero(f, 0, if under_word { word } else { zero });
            let mask = f.b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[some])));
            let lane = f.b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
            let next = f.b.block();
            f.b.jump(0, next);
            f.b.effect_phi(next);
            f.b.m.blocks[next].exec = ExecMask(mask);
            let first = f.b.value(next, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane])));
            (next, is_zero(f, next, first))
        });
        assert_eq!(plain, !under_word);
    }
}

/// Every invocation reads the one word the workgroup voted, so a vote may be cast on bits the halves see differently.
#[test]
fn a_vote_read_back_after_its_barrier_is_one_word_for_both_halves() {
    let plain = plain_after(Fixture::split(), |f, word| {
        let take_yes = is_zero(f, 0, word);
        let take_no = f.b.value(0, Ty::BOOL, Op::Bits(0));
        let clear = f.b.value(0, Ty::U32, Op::Host(HostOp::VoteClear));
        wait(f, None);
        let publish = f.b.value(0, Ty::U32, Op::Host(HostOp::VotePublish { clear, take_yes, take_no }));
        wait(f, None);
        let voted = f.b.value(0, Ty::U32, Op::Host(HostOp::VoteRead { clear, publish }));
        (0, is_zero(f, 0, voted))
    });
    assert!(plain);
}

/// A subgroup vote names no operand the word reaches, yet its last answer comes from however many passes the word allows.
#[test]
fn how_often_a_subgroup_vote_runs_still_decides() {
    for by_word in [true, false] {
        let plain = plain_after(Fixture::new(), |f, word| {
            let zero = f.zero;
            let one = f.b.value(0, Ty::U32, Op::Bits(1));
            let bound = if by_word { word } else { one };
            let lane = f.b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
            let mine = is_zero(f, 0, lane);
            let (head, latch, exit) = (f.b.block(), f.b.block(), f.b.block());
            f.b.jump(0, head);
            let i = f.b.phi(head, Ty::U32);
            let any = f.b.value(head, Ty::BOOL, Op::Host(HostOp::SubgroupAnyBool { pred: mine }));
            let more = f.b.value(head, Ty::BOOL, cmp_lt(i, bound));
            f.b.branch(head, more, latch, exit);
            for b in [head, latch, exit] {
                f.b.effect_phi(b);
            }
            let next = f.b.value(latch, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
            f.b.jump(latch, head);
            f.b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(latch, 0), next)]);
            (exit, any)
        });
        assert_eq!(plain, !by_word);
    }
}
