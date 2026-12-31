use super::tests::*;
use super::*;
use crate::v2::host::{ChunkGeometry, RelaxedView, ScratchBounds};
use crate::v2::ir::{Address, AtomicOp, ImageDim, ImageShape, IntOp, MemFlags, Width};
use crate::v2::wave::build::*;
use MemSpace::{Buffer, Scalar as Smem};
use ResourceType::{Srv, Uav};

const BUF: Ty = Ty::Desc(DescKind::Buffer);
const IMG: Ty = Ty::Desc(DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false }));
pub(super) const GLC: MemFlags = MemFlags { glc: true, slc: false, dlc: false, swizzled: false, d16: false, unorm: false, a16: false, tfe: false, lwe: false, byte: false, non_uniform: false, inferred_kind: false, unsynced: false };
pub(super) const REFUSAL: &str = "relaxed view plan on an access that may see the module's writes";

/// A module with one SRV and one UAV entry of a table, and one UAV image.
pub(super) struct Fixture {
    pub b: Build,
    pub zero: ValueId,
    pub srv: ValueId,
    pub uav: ValueId,
    image: ValueId,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Event {
    Store,
    GlobalStore,
    BufferAtomic,
    ImageStore,
    ImageAtomic,
    PlainUavLoad,
    GlcLoad,
    DlcLoad,
    GlcImageLoad,
}

impl Fixture {
    pub fn new() -> Self {
        Self::over(Build::cs(Width::W32, [32, 1, 1]))
    }

    /// One 64-lane guest wave, sealed as `SplitExchange`.
    pub fn split() -> Self {
        Self::over(Build::cs(Width::W64, [64, 1, 1]))
    }

    fn over(mut b: Build) -> Self {
        b.m.lds_bytes = 256;
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let one = b.value(0, Ty::U32, Op::Bits(1));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let srv = desc_table(&mut b, 0, BUF, 0, zero, Srv, TableBounds::Header);
        let uav = desc_table(&mut b, 0, BUF, 0, one, Uav, TableBounds::Header);
        let image = desc_table(&mut b, 0, IMG, 0, two, Uav, TableBounds::Header);
        Self { b, zero, srv, uav, image }
    }

    fn block(&mut self) -> usize {
        self.b.block()
    }

    pub fn load_of(&mut self, block: usize, desc: ValueId, space: MemSpace, flags: MemFlags) -> ValueId {
        let zero = self.zero;
        self.b.effect(block, |after| {
            let Op::Mem(mut a) = buf_load_ty(after, desc, space, Ty::U32, Some(zero), 0) else { unreachable!() };
            a.flags = flags;
            Op::Mem(a)
        })
    }

    fn load(&mut self, block: usize, space: MemSpace) -> ValueId {
        self.load_of(block, self.srv, space, MemFlags::default())
    }

    pub fn event(&mut self, block: usize, event: Event) -> ValueId {
        let (zero, uav, image) = (self.zero, self.uav, self.image);
        let atomic = MemOp::Atomic { op: AtomicOp::Add, returns: false };
        let on_image = |after, op, data: &[ValueId], result| img_mem(after, (image, None), op, vec![zero, zero], data, result, None);
        let edited = |op: Op, edit: &dyn Fn(&mut MemAccess)| {
            let Op::Mem(mut a) = op else { unreachable!() };
            edit(&mut a);
            Op::Mem(a)
        };
        match event {
            Event::Store => self.b.effect(block, |a| buf_store(a, uav, Buffer, Some(zero), zero)),
            Event::GlobalStore => {
                let at = self.b.value(0, Ty::U64, Op::Bits(0));
                self.b.effect(block, |a| global_store(a, at, zero))
            }
            Event::BufferAtomic => {
                self.b.effect(block, |a| edited(buf_store(a, uav, Buffer, Some(zero), zero), &|m| m.op = atomic))
            }
            Event::ImageStore => {
                self.b.effect(block, |a| edited(on_image(a, MemOp::Image(ImageOp::Store { mip: false }), &[zero], None), &|m| m.dmask = 1))
            }
            Event::ImageAtomic => self.b.effect(block, |a| edited(on_image(a, atomic, &[zero], None), &|m| m.dmask = 1)),
            Event::PlainUavLoad => self.load_of(block, uav, Buffer, MemFlags::default()),
            Event::GlcLoad => self.load_of(block, uav, Buffer, GLC),
            Event::DlcLoad => self.load_of(block, uav, Buffer, MemFlags { glc: false, dlc: true, ..GLC }),
            Event::GlcImageLoad => self.b.effect(block, |a| {
                edited(on_image(a, MemOp::Image(ImageOp::Load { mip: false }), &[], Some(Ty::U32)), &|m| (m.dmask, m.flags) = (1, GLC))
            }),
        }
    }

    pub fn barrier(&mut self, block: usize) {
        self.b.effect(block, barrier);
    }

    pub fn seal(mut self) -> HostModule {
        self.b.close_effect_phis();
        self.b.m.verify().unwrap();
        let mut host = host_native(self.b);
        if host.module.guest == Width::W64 {
            let geometry = ChunkGeometry::new(64, 32, 64).unwrap();
            (host.model, host.width, host.chunks) = (WaveModel::SplitExchange, Width::W32, 2);
            host.scratch = Some(ScratchBounds { geometry, cap: 1024 });
        }
        run_pass(&mut host, Some(Width::W32), None, false).unwrap();
        host.verify().unwrap();
        host
    }
}

fn plain(host: &HostModule, load: ValueId) -> bool {
    match host.mem_meta.mem_plan[&load].relaxed_view {
        Some(view) => {
            assert_eq!(view, RelaxedView::Early);
            true
        }
        None => false,
    }
}

pub(super) fn refusal(host: &HostModule) -> &'static str {
    match host.verify() {
        Err(V2Error::Refused(r)) => r.obligation,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// Exchanges two neighbours of one block's effect chain, `second` being its last effect.
pub(super) fn swap(host: &mut HostModule, first: ValueId, second: ValueId) {
    let Op::Mem(a) = &mut host.module.values[first.index()].op else { unreachable!() };
    let before = std::mem::replace(&mut a.after, EffectId(second));
    let Op::Mem(a) = &mut host.module.values[second.index()].op else { unreachable!() };
    a.after = before;
    let block = host.module.blocks.iter_mut().find(|b| b.instructions.contains(&first)).unwrap();
    let at = |id| block.instructions.iter().position(|&x| x == id).unwrap();
    let (i, j) = (at(first), at(second));
    block.instructions.swap(i, j);
}

#[test]
fn a_read_only_load_is_plain_until_something_orders_a_write_before_it() {
    for space in [Smem, Buffer] {
        for (event, late) in [
            (Event::Store, true),
            (Event::GlobalStore, true),
            (Event::BufferAtomic, true),
            (Event::ImageStore, false),
            (Event::ImageAtomic, true),
            (Event::PlainUavLoad, false),
            (Event::GlcLoad, true),
            (Event::DlcLoad, true),
            (Event::GlcImageLoad, true),
        ] {
            let mut f = Fixture::new();
            let before = f.load(0, space);
            f.event(0, event);
            f.barrier(0);
            let after = f.load(0, space);
            f.event(0, Event::Store);
            let host = f.seal();
            assert!(plain(&host, before), "{space:?} load before {event:?}");
            assert_eq!(plain(&host, after), !late, "{space:?} load after {event:?}");
        }
    }
}

#[test]
fn only_plain_loads_of_read_only_views_qualify() {
    let default = MemFlags::default();
    for space in [Smem, Buffer] {
        for (flags, want) in [
            (default, true),
            (MemFlags { inferred_kind: true, ..default }, true),
            (GLC, false),
            (MemFlags { dlc: true, ..default }, false),
        ] {
            let mut f = Fixture::new();
            let load = f.load_of(0, f.srv, space, flags);
            f.event(0, Event::Store);
            assert_eq!(plain(&f.seal(), load), want, "{space:?} {flags:?}");
        }
        let mut f = Fixture::new();
        let load = f.load_of(0, f.uav, space, default);
        f.event(0, Event::Store);
        assert!(!plain(&f.seal(), load), "{space:?} load of a UAV");
    }
}

#[test]
fn a_write_on_one_arm_reaches_the_join_but_not_the_other_arm() {
    let mut f = Fixture::new();
    let condition = f.b.value(0, Ty::BOOL, Op::Bits(1));
    let (yes, no, join) = (f.block(), f.block(), f.block());
    f.b.branch(0, condition, yes, no);
    f.b.jump(yes, join);
    f.b.jump(no, join);
    for b in [yes, no, join] {
        f.b.effect_phi(b);
    }
    f.event(yes, Event::Store);
    let (other, joined) = (f.load(no, Buffer), f.load(join, Buffer));
    let host = f.seal();
    assert!(plain(&host, other), "no path leads from the write to the other arm");
    assert!(!plain(&host, joined), "the join follows the write");
}

/// Groups that hand data over through a flag: the reader's arm holds no write, only the read that shows the flag.
#[test]
fn a_flag_read_on_the_loads_own_arm_keeps_its_view_coherent() {
    for (flag, late) in [(Event::GlcLoad, true), (Event::ImageAtomic, true), (Event::PlainUavLoad, false)] {
        let mut f = Fixture::new();
        let condition = f.b.value(0, Ty::BOOL, Op::Bits(1));
        let (writer, reader) = (f.block(), f.block());
        f.b.branch(0, condition, writer, reader);
        f.b.effect_phi(writer);
        f.b.effect_phi(reader);
        f.event(writer, Event::Store);
        f.event(reader, flag);
        let load = f.load(reader, Buffer);
        assert_eq!(plain(&f.seal(), load), !late, "{flag:?}");
    }
}

#[test]
fn a_later_write_of_a_loop_body_precedes_the_next_iterations_load() {
    for writes in [true, false] {
        let mut f = Fixture::new();
        let (header, body, exit) = (f.block(), f.block(), f.block());
        let first = f.load(0, Smem);
        f.b.jump(0, header);
        let i = f.b.phi(header, Ty::U32);
        f.b.effect_phi(header);
        let four = f.b.value(0, Ty::U32, Op::Bits(4));
        let one = f.b.value(0, Ty::U32, Op::Bits(1));
        let more = f.b.value(header, Ty::BOOL, cmp_lt(i, four));
        f.b.branch(header, more, body, exit);
        f.b.effect_phi(body);
        f.b.effect_phi(exit);
        let load = f.load(body, Smem);
        if writes {
            f.event(body, Event::Store);
        }
        let next = f.b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
        f.b.jump(body, header);
        let zero = f.zero;
        f.b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(body, 0), next)]);
        f.event(exit, Event::Store);
        let host = f.seal();
        assert!(plain(&host, first), "the preheader runs once, before every write");
        assert_eq!(plain(&host, load), !writes, "body writes: {writes}");
    }
}

#[test]
fn host_verify_refuses_an_early_load_that_a_write_overtook() {
    for event in [Event::Store, Event::ImageAtomic, Event::GlcLoad] {
        let mut f = Fixture::new();
        let load = f.load(0, Buffer);
        let late = f.event(0, event);
        if !matches!(event, Event::Store) {
            let (block, zero, uav) = (f.block(), f.zero, f.uav);
            f.b.jump(0, block);
            f.b.effect_phi(block);
            f.b.effect(block, |a| buf_store(a, uav, Buffer, Some(zero), zero));
        }
        let mut host = f.seal();
        assert!(plain(&host, load), "{event:?}");
        for phi in &mut host.module.values {
            if let (Ty::Effect, Op::Phi(arms)) = (phi.ty, &mut phi.op) {
                arms.iter_mut().filter(|a| a.1 == late).for_each(|a| a.1 = load);
            }
        }
        swap(&mut host, load, late);
        assert_eq!(refusal(&host), REFUSAL, "{event:?}");

        host.refresh_relaxed_views();
        assert!(!plain(&host, load), "{event:?}: the moved load reads the coherent view again");
        host.verify().unwrap();
    }
}

/// `lower_desc` replaces the descriptor by a slot, which must not lose the path proof.
#[test]
fn a_lowered_early_load_still_verifies() {
    let mut f = Fixture::new();
    let load = f.load(0, Buffer);
    let store = f.event(0, Event::Store);
    let mut host = f.seal();
    let null = ValueId(host.module.values.iter().position(|v| v.op == Op::Bits(0)).unwrap() as u32);
    let Op::Mem(a) = &mut host.module.values[load.index()].op else { unreachable!() };
    a.descriptor = None;
    a.address = Address::BufferSlot { slot: null, byte: null };
    host.verify().unwrap();
    swap(&mut host, load, store);
    assert_eq!(refusal(&host), REFUSAL);
}
