use super::tests_early::*;
use super::*;
use crate::v2::host::RelaxedView;
use crate::v2::ir::{CmpOp, IntOp, MemFlags};
use crate::v2::wave::build::*;
use MemSpace::{Buffer, Scalar as Smem};

pub(super) const UNSYNCED: MemFlags = MemFlags { glc: false, unsynced: true, ..GLC };

pub(super) fn view(host: &HostModule, load: ValueId) -> Option<RelaxedView> {
    host.mem_meta.mem_plan[&load].relaxed_view
}

pub(super) fn unsynced(f: &mut Fixture, block: usize) -> ValueId {
    f.load_of(block, f.srv, Smem, UNSYNCED)
}

#[test]
fn a_scalar_load_the_guest_never_synced_reads_a_plain_view() {
    for (space, flags, event, barrier, want) in [
        (Smem, UNSYNCED, None, false, Some(RelaxedView::Unsynced)),
        (Smem, UNSYNCED, Some(Event::ImageStore), false, Some(RelaxedView::Unsynced)),
        (Smem, MemFlags::default(), None, false, None),
        (Smem, MemFlags { glc: true, ..UNSYNCED }, None, false, None),
        (Buffer, UNSYNCED, None, false, None),
        (Smem, UNSYNCED, None, true, None),
        (Smem, UNSYNCED, Some(Event::BufferAtomic), false, None),
        (Smem, UNSYNCED, Some(Event::ImageAtomic), false, None),
        (Smem, UNSYNCED, Some(Event::GlcLoad), false, None),
    ] {
        let mut f = Fixture::new();
        f.event(0, Event::Store);
        event.map(|e| f.event(0, e));
        if barrier {
            f.barrier(0);
        }
        let load = f.load_of(0, f.srv, space, flags);
        assert_eq!(view(&f.seal(), load), want, "{space:?} {flags:?} {event:?} barrier {barrier}");
    }
    let mut f = Fixture::new();
    f.event(0, Event::Store);
    let load = f.load_of(0, f.uav, Smem, UNSYNCED);
    assert_eq!(view(&f.seal(), load), None, "a UAV");
}

/// How the loaded word reaches the branch that decides `barrier`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Reach {
    Condition,
    Phi,
    Address,
    Unrelated,
}

/// Split halves may read different bits, and a barrier only one half reaches never completes.
#[test]
fn an_unsynced_word_never_decides_a_barrier() {
    for (reach, barrier, want) in [
        (Reach::Condition, true, false),
        (Reach::Phi, true, false),
        (Reach::Address, true, false),
        (Reach::Unrelated, true, true),
        (Reach::Condition, false, true),
        (Reach::Phi, false, true),
    ] {
        let mut f = Fixture::new();
        let (zero, srv) = (f.zero, f.srv);
        f.event(0, Event::Store);
        let load = unsynced(&mut f, 0);
        let word = f.b.value(0, Ty::U32, Op::Loaded(EffectId(load)));
        let is_zero = |f: &mut Fixture, block: usize, x: ValueId| {
            f.b.value(block, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, args(&[x, zero])))
        };
        let (arm, head, sync, exit) = (f.b.block(), f.b.block(), f.b.block(), f.b.block());
        let first = is_zero(&mut f, 0, word);
        f.b.branch(0, first, arm, head);
        f.b.jump(arm, head);
        let one = f.b.value(0, Ty::U32, Op::Bits(1));
        let picked = f.b.phi(head, Ty::U32);
        f.b.set_phi(picked, vec![(edge_id(0, 1), zero), (edge_id(arm, 0), one)]);
        for b in [arm, head] {
            f.b.effect_phi(b);
        }
        let decides = match reach {
            Reach::Condition => word,
            Reach::Phi => picked,
            Reach::Address => {
                let other = f.b.effect(head, |a| buffer_load(a, srv, word, ValueId(0), false));
                f.b.value(head, Ty::U32, Op::Loaded(EffectId(other)))
            }
            Reach::Unrelated => zero,
        };
        let second = is_zero(&mut f, head, decides);
        f.b.branch(head, second, sync, exit);
        f.b.effect_phi(sync);
        f.b.effect_phi(exit);
        if barrier {
            f.barrier(sync);
        }
        f.b.jump(sync, exit);
        let host = f.seal();
        assert_eq!(view(&host, load), want.then_some(RelaxedView::Unsynced), "{reach:?} barrier {barrier}");
    }
}

#[test]
fn host_verify_refuses_an_unsynced_plan_that_lost_its_proof() {
    let sealed = || {
        let mut f = Fixture::new();
        f.event(0, Event::Store);
        let load = unsynced(&mut f, 0);
        let atomic = f.event(0, Event::ImageAtomic);
        let host = f.seal();
        assert_eq!(view(&host, load), Some(RelaxedView::Unsynced));
        (host, load, atomic)
    };
    let edits: [&dyn Fn(&mut MemAccess); 3] =
        [&|a| a.flags.unsynced = false, &|a| a.space = Buffer, &|a| a.flags.glc = true];
    for (i, edit) in edits.iter().enumerate() {
        let (mut host, load, _) = sealed();
        let Op::Mem(a) = &mut host.module.values[load.index()].op else { unreachable!() };
        edit(a);
        assert_eq!(refusal(&host), REFUSAL, "edit {i}");
    }
    let (mut host, load, atomic) = sealed();
    swap(&mut host, load, atomic);
    assert_eq!(refusal(&host), REFUSAL, "an atomic moved above the load");
    host.refresh_relaxed_views();
    assert_eq!(view(&host, load), None);
    host.verify().unwrap();
}
