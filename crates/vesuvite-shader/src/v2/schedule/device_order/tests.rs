use super::*;
use crate::ResourceType::{Srv, Uav};
use crate::v2::contracts::{RELEASED, WaveModel};
use crate::v2::ir::{Address, AtomicOp, BARRIER_DEVICE_FENCE_SEMANTICS, ImageDim, ImageShape, IntOp, ResourceProvenance, TableBounds, Width};
use crate::v2::schedule::WaveSchedule;
use crate::v2::wave::barriers::BarrierPlan;
use crate::v2::wave::build::*;

const NEW: Released = Released { narrow_barriers: true, plain_views: true, ..RELEASED };
const OLD: Released = Released { narrow_barriers: false, plain_views: false, ..NEW };
const NONE: Memories = Memories::NONE;
const BUFFERS: Memories = Memories::BUFFERS;
const IMAGES: Memories = Memories::IMAGES;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Do {
    ReadBuffer,
    ReadSrv,
    WriteBuffer,
    WriteAddress,
    ReadImage,
    WriteImage,
    MeasureImage,
    AtomicBuffer,
    AtomicImage,
    GlcRead,
    Shared,
}
use Do::*;

struct Program {
    b: Build,
    zero: ValueId,
    /// An SRV and two UAV buffers, then two UAV pictures.
    views: [ValueId; 5],
    flip: usize,
}

impl Program {
    fn new() -> Self {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        b.m.lds_bytes = 256;
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let picture = DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false });
        let views = [(DescKind::Buffer, Srv), (DescKind::Buffer, Uav), (DescKind::Buffer, Uav), (picture, Uav), (picture, Uav)];
        let mut entry = 0;
        let views = views.map(|(ty, kind)| {
            let index = b.value(0, Ty::U32, Op::Bits(entry));
            entry += 1;
            b.value(0, Ty::Desc(ty), Op::Descriptor(ResourceProvenance::Table { slot: 0, index, kind, bounds: TableBounds::Header }))
        });
        Self { b, zero, views, flip: 0 }
    }

    /// Each access of a kind takes the other view of it than the one before.
    fn run(&mut self, block: usize, what: Do) {
        let zero = self.zero;
        self.flip ^= 1;
        let (srv, buffer, image) = (self.views[0], self.views[1 + self.flip], self.views[3 + self.flip]);
        let offset = Address::Offset { index: None, offset: Some(zero), soffset: None, constant: 0 };
        let texel = Address::Image { coords: vec![zero, zero], offset: None, bias: None, compare: None, lod: None, gradients: Vec::new() };
        let atomic = MemOp::Atomic { op: AtomicOp::Add, returns: false };
        let (op, view, space, at, data) = match what {
            ReadBuffer | GlcRead => (MemOp::Load, buffer, MemSpace::Buffer, offset, None),
            ReadSrv => (MemOp::Load, srv, MemSpace::Scalar, offset, None),
            WriteBuffer => (MemOp::Store, buffer, MemSpace::Buffer, offset, Some(zero)),
            AtomicBuffer => (atomic, buffer, MemSpace::Buffer, offset, Some(zero)),
            ReadImage => (MemOp::Image(ImageOp::Load { mip: false }), image, MemSpace::Image, texel, None),
            MeasureImage => (MemOp::Image(ImageOp::GetResinfo), image, MemSpace::Image, texel, None),
            WriteImage => (MemOp::Image(ImageOp::Store { mip: false }), image, MemSpace::Image, texel, Some(zero)),
            AtomicImage => (atomic, image, MemSpace::Image, texel, Some(zero)),
            WriteAddress => {
                let at = self.b.value(block, Ty::U64, Op::Bits(0));
                self.b.effect(block, |after| global_store(after, at, zero));
                return;
            }
            Shared => {
                self.b.effect(block, |after| lds_store(after, zero, zero));
                return;
            }
        };
        self.b.effect(block, |after| {
            let Op::Mem(mut a) = mem(after, op, space, at, data.as_slice()) else { unreachable!() };
            (a.descriptor, a.flags.glc) = (Some(view), what == GlcRead);
            if space == MemSpace::Image {
                a.dmask = 1;
                a.result = data.is_none().then_some(Ty::U32);
            }
            Op::Mem(a)
        });
    }

    fn all(&mut self, block: usize, what: &[Do]) {
        what.iter().for_each(|&w| self.run(block, w));
    }

    fn barrier(&mut self, block: usize) -> ValueId {
        self.b.effect(block, barrier)
    }

    fn fence(&mut self, block: usize) -> ValueId {
        self.b.effect(block, |after| Op::Host(HostOp::WorkgroupBarrier { after, slot: None, scope: HostScope::Device, semantics: BARRIER_DEVICE_FENCE_SEMANTICS }))
    }

    fn order(mut self, released: Released) -> DeviceOrder {
        self.b.close_effect_phis();
        self.b.m.verify().unwrap();
        let blocks = WaveSchedule::lower(&self.b.m, WaveModel::Native(Width::W32), &BarrierPlan::default(), None).blocks;
        DeviceOrder::of(&self.b.m, None, &blocks, released)
    }
}

/// The reach and the coherent kinds of one barrier between `before` and `after`.
fn between(before: &[Do], after: &[Do], released: Released) -> (Reach, Memories) {
    let mut p = Program::new();
    p.all(0, before);
    let barrier = p.barrier(0);
    p.all(0, after);
    let order = p.order(released);
    (order.reach(barrier), order.coherent)
}

#[test]
fn a_barrier_reaches_as_far_as_the_accesses_on_its_two_sides_meet() {
    let cases: [(&[Do], &[Do], Reach, Memories); 22] = [
        // TAA2's shape: everything is written behind the last barrier.
        (&[ReadSrv, Shared], &[WriteImage, WriteImage], Reach::Shared, NONE),
        (&[WriteImage], &[Shared], Reach::Shared, NONE),
        (&[WriteImage], &[ReadSrv, ReadBuffer], Reach::Shared, NONE),
        (&[WriteBuffer], &[ReadImage], Reach::Shared, NONE),
        (&[ReadBuffer, ReadImage], &[ReadBuffer, ReadImage, WriteImage], Reach::Group, NONE),
        (&[WriteImage], &[MeasureImage], Reach::Shared, NONE),
        // A read the barrier keeps ahead of another lane's write needs the order, but no write has to be shown.
        (&[ReadImage], &[WriteImage], Reach::Group, NONE),
        (&[ReadSrv], &[WriteBuffer], Reach::Group, NONE),
        (&[ReadBuffer], &[WriteAddress], Reach::Group, NONE),
        (&[WriteImage], &[WriteImage], Reach::Device, NONE),
        (&[WriteBuffer], &[WriteAddress], Reach::Device, NONE),
        (&[WriteImage], &[ReadImage], Reach::Device, IMAGES),
        (&[WriteBuffer], &[ReadBuffer], Reach::Device, BUFFERS),
        (&[WriteBuffer], &[ReadSrv], Reach::Device, BUFFERS),
        (&[WriteAddress], &[ReadBuffer], Reach::Device, BUFFERS),
        (&[WriteImage, WriteBuffer], &[ReadBuffer, WriteImage], Reach::Device, BUFFERS),
        (&[WriteImage, WriteBuffer], &[ReadBuffer, ReadImage], Reach::Device, Memories::ALL),
        // What an atomic or a GLC read tells another group is ordered by the barrier beside it, in every kind.
        (&[WriteImage], &[AtomicBuffer], Reach::Device, IMAGES),
        (&[AtomicBuffer], &[ReadImage], Reach::Device, IMAGES),
        (&[WriteBuffer], &[AtomicImage], Reach::Device, BUFFERS),
        (&[GlcRead], &[ReadImage, WriteBuffer], Reach::Device, IMAGES),
        (&[AtomicImage], &[Shared], Reach::Shared, NONE),
    ];
    for (before, after, reach, coherent) in cases {
        assert_eq!(between(before, after, NEW), (reach, coherent), "{before:?} | {after:?}");
        let writes = before.iter().chain(after).any(|w| !matches!(w, ReadBuffer | ReadSrv | ReadImage | MeasureImage | GlcRead | Shared));
        let whole = if writes { (Reach::Device, Memories::ALL) } else { (Reach::Shared, NONE) };
        assert_eq!(between(before, after, OLD), whole, "switched off: {before:?} | {after:?}");
    }
}

#[test]
fn each_switch_leaves_the_other_part_alone() {
    let marks = Released { narrow_barriers: false, ..NEW };
    let reach = Released { plain_views: false, ..NEW };
    assert_eq!(between(&[Shared], &[WriteImage], marks), (Reach::Device, NONE));
    assert_eq!(between(&[Shared], &[WriteImage], reach), (Reach::Shared, Memories::ALL));
}

/// Read, barrier, write: in a loop the write of one round comes before the barrier and the read of the next.
#[test]
fn a_loop_brings_what_is_written_last_back_before_the_barrier() {
    for looped in [false, true] {
        let mut p = Program::new();
        let (header, body, exit) = (p.b.block(), p.b.block(), p.b.block());
        p.b.jump(0, header);
        let i = p.b.phi(header, Ty::U32);
        p.b.effect_phi(header);
        let four = p.b.value(0, Ty::U32, Op::Bits(4));
        let one = p.b.value(0, Ty::U32, Op::Bits(1));
        let more = p.b.value(header, Ty::BOOL, cmp_lt(i, four));
        p.b.branch(header, more, body, exit);
        p.b.effect_phi(body);
        p.b.effect_phi(exit);
        let (at, zero) = (if looped { body } else { exit }, p.zero);
        p.run(at, ReadImage);
        let barrier = p.barrier(at);
        p.run(at, WriteImage);
        let next = p.b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
        p.b.jump(body, header);
        p.b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(body, 0), next)]);
        let order = p.order(NEW);
        let want = if looped { (Reach::Device, IMAGES) } else { (Reach::Group, NONE) };
        assert_eq!((order.reach(barrier), order.coherent), want, "looped {looped}");
    }
}

#[test]
fn a_write_on_one_arm_never_meets_a_barrier_on_the_other() {
    for joined in [false, true] {
        let mut p = Program::new();
        let condition = p.b.value(0, Ty::BOOL, Op::Bits(1));
        let (yes, no, join) = (p.b.block(), p.b.block(), p.b.block());
        p.b.branch(0, condition, yes, no);
        p.b.jump(yes, join);
        p.b.jump(no, join);
        for b in [yes, no, join] {
            p.b.effect_phi(b);
        }
        p.run(yes, WriteBuffer);
        let barrier = p.barrier(if joined { join } else { no });
        p.run(join, ReadBuffer);
        let want = if joined { (Reach::Device, BUFFERS) } else { (Reach::Shared, NONE) };
        let order = p.order(NEW);
        assert_eq!((order.reach(barrier), order.coherent), want, "barrier behind the join: {joined}");
    }
}

/// A fence between the halves of a wave stands where they meet in device memory, so it never falls back to shared memory.
#[test]
fn a_device_fence_keeps_device_memory_in_order_whatever_the_passes_left() {
    for (before, after, want) in [
        (ReadImage, WriteImage, (Reach::Group, NONE)),
        (Shared, WriteImage, (Reach::Group, NONE)),
        (WriteImage, WriteImage, (Reach::Device, NONE)),
        (WriteImage, ReadImage, (Reach::Device, IMAGES)),
    ] {
        let mut p = Program::new();
        p.run(0, before);
        let fence = p.fence(0);
        p.run(0, after);
        let order = p.order(NEW);
        assert_eq!((order.reach(fence), order.coherent), want, "{before:?} | {after:?}");
    }
}

/// Views that lose the mark must not become views a driver may take for separate memory.
#[test]
fn what_is_ordered_without_the_mark_stays_aliased() {
    for (before, after, aliased) in [
        (&[ReadSrv][..], &[WriteImage][..], Memories::ALL),
        (&[WriteBuffer], &[ReadBuffer], IMAGES),
        (&[ReadSrv], &[ReadImage], NONE),
    ] {
        let mut p = Program::new();
        p.all(0, before);
        p.barrier(0);
        p.all(0, after);
        assert_eq!(p.order(NEW).aliased, aliased, "{before:?} | {after:?}");
    }
}
