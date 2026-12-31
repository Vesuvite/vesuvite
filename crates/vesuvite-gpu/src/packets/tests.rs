//! Every kind comes back as its call passed it, whatever the title then writes over its arguments. Chunks and damage have their tests in `stream::tests`.

use std::collections::HashSet;
use std::time::Instant;

use vesuvite_gpu_abi::{ImageId, Rect, Viewport};

use super::kinds::*;
use super::*;
use crate::descriptor::cardrec::TableNote;
use crate::descriptor::{TargetRef, create_dsv, create_rtv};
use crate::draw::{IndexView, VertexView};
use crate::host::RecordFault;
use crate::list::{Barrier, CopyLocation, IndirectRefusal};
use crate::object::This;

fn object(at: usize) -> This {
    at as This
}

/// A texture of the title's: a packet that names a resource looks at it as it is encoded.
fn resource() -> This {
    let mut desc = [0u32; 14];
    (desc[0], desc[4], desc[6], desc[7], desc[8], desc[9]) = (3, 64, 64, 1 | 1 << 16, 28, 1);
    crate::resource::test_committed_texture(&desc)
}

/// A target descriptor slot of the title's.
struct Slot(Box<[u64; 16]>);

impl Slot {
    fn color(resource: This) -> Self {
        let mut slot = Self(Box::new([0; 16]));
        create_rtv(std::ptr::null(), resource, &[28, 4, 0, 0, 0, 0], slot.handle());
        slot
    }

    fn depth(resource: This) -> Self {
        let mut slot = Self(Box::new([0; 16]));
        create_dsv(std::ptr::null(), resource, &[40, 3, 0, 0, 0, 0], slot.handle());
        slot
    }

    fn handle(&mut self) -> u64 {
        self.0.as_mut_ptr() as u64
    }
}

fn location(resource: u64, kind: u64, offset: u64) -> CopyLocation {
    // SAFETY: a location's 48 bytes: resource, kind, and the footprint of 28 bytes.
    unsafe { std::mem::transmute([resource, kind, offset, 28 | 64 << 32, 32 | 1 << 32, 256]) }
}

/// The bytes of a location that are not padding.
fn located(location: Option<CopyLocation>) -> Option<Vec<u8>> {
    location.map(|l| {
        // SAFETY: plain values, but for the padding behind the kind and the footprint, which is left out.
        let part = |at: usize, len| unsafe { std::slice::from_raw_parts((&raw const l).cast::<u8>().add(at), len) };
        [part(0, 12), part(16, 28)].concat()
    })
}

fn barrier_words(barriers: &[Barrier]) -> &[[u64; 4]] {
    // SAFETY: a barrier is 32 bytes without padding.
    unsafe { std::slice::from_raw_parts(barriers.as_ptr().cast(), barriers.len()) }
}

fn next<'a>(packets: &'a mut Taken, seen: &mut HashSet<Kind>) -> Packet<'a> {
    let packet = packets.next().expect("a packet");
    seen.insert(packet.kind());
    packet
}

/// The next packet's payload, which must be of kind `$kind`: a copy of a fixed one, the fields of the others.
macro_rules! expect {
    ($from:ident, $seen:ident, $kind:ident { $($field:ident),* }) => {
        let Packet::$kind { $($field),* } = next(&mut $from, &mut $seen) else { panic!(concat!("no ", stringify!($kind))) };
    };
    ($from:ident, $seen:ident, $kind:ident) => {
        match next(&mut $from, &mut $seen) {
            Packet::$kind(packet) => *packet,
            other => panic!("{:?} for {}", other.kind(), stringify!($kind)),
        }
    };
}

#[test]
fn every_kind_comes_back_as_it_was_passed() {
    let mut seen = HashSet::new();
    let mut s = Stream::new();

    // Kinds with arrays; each array is written over before the packets are read.
    let mut viewports = [Viewport { top_left_x: 1.0, width: 1280.0, height: 720.0, max_depth: 1.0, ..Default::default() }, Viewport::default()];
    let mut rects = [Rect { left: 1, top: 2, right: 3, bottom: 4 }, Rect { left: -5, top: 6, right: 7, bottom: 8 }, Rect::default()];
    let mut heaps = [object(0x1000), object(0x2000)];
    let mut values = [11, 12, 13, 14, 15];
    let mut views = [VertexView { address: 0x10_0000_0001, size: 2, stride: 3 }, VertexView { address: 4, size: 5, stride: 6 }];
    // SAFETY: a barrier is 32 bytes without padding.
    let mut barriers: [Barrier; 3] = unsafe { std::mem::transmute([[0u64, resource() as u64, 1 << 32, 4], [2, 0, 0, 0], [1, resource() as u64, resource() as u64, 0]]) };
    let (viewports_were, rects_were, heaps_were, values_were, views_were) = (viewports, rects, heaps, values, views);
    let barriers_were = barrier_words(&barriers).to_vec();
    let (color, other, depth) = (object(0x7000), object(0x7100), object(0x7200));
    let mut slots = [Slot::color(color), Slot::color(other), Slot::depth(depth), Slot::color(std::ptr::null())];
    let handles = slots.each_mut().map(Slot::handle);
    let mut targets = [TargetRef::rtv(handles[0]), TargetRef::rtv(handles[1]), TargetRef::rtv(handles[3])];

    s.viewports(Some(&viewports));
    s.scissors(Some(&rects));
    s.heaps(Some(&heaps));
    s.constants(true, 3, 7, Some(&values));
    s.constants(false, 4, 8, Some(&values[..1]));
    s.vertex_buffers(2, &views);
    s.barriers(Some(&barriers));
    s.targets(Some(&targets), Some(TargetRef::dsv(handles[2])));
    s.clear_color(targets[0], [0.25, 0.5, 0.75, 1.0], Some(&rects[..1]));
    s.clear_depth(TargetRef::dsv(handles[2]), 3, 0.5, 0xFE, Some(&rects));
    s.table(true, 5, 0x20_0000_0040, TableNote::Fill(crate::tablefill::Filled { layout: 0x99, says: 7 }), None);
    s.table(false, 6, 0x30_0000_0080, TableNote::Nothing, Some(77));
    s.table(false, 7, 0x40, TableNote::Fill(crate::tablefill::Filled { layout: 0x9A, says: 7 }), Some(0));
    s.table(true, 8, 0x50, TableNote::Nothing, None);

    viewports.fill(Viewport { width: 9.0, ..Default::default() });
    rects.fill(Rect { left: 99, ..Default::default() });
    heaps.fill(object(0x9000));
    values.fill(99);
    views.fill(VertexView { address: 99, size: 99, stride: 99 });
    let another = barriers[1];
    barriers.fill(another);
    targets.fill(TargetRef::default());
    slots.iter_mut().for_each(|slot| slot.0.fill(0));

    let mut p = s.take();
    expect!(p, seen, Viewports { viewports });
    assert_eq!(viewports, Some(&viewports_were[..]));
    expect!(p, seen, Scissors { rects });
    assert_eq!(rects, Some(&rects_were[..]));
    expect!(p, seen, Heaps { heaps });
    assert_eq!(heaps, Some(&heaps_were[..]));
    expect!(p, seen, Constants { compute, slot, offset, values });
    assert_eq!((compute, slot, offset, values), (true, 3, 7, Some(&values_were[..])));
    expect!(p, seen, Constants { compute, slot, offset, values });
    assert_eq!((compute, slot, offset, values), (false, 4, 8, Some(&values_were[..1])));
    expect!(p, seen, VertexBuffers { start, views });
    assert_eq!((start, views), (2, &views_were[..]));
    expect!(p, seen, Barriers { barriers });
    assert_eq!(barrier_words(barriers.unwrap()), barriers_were);
    expect!(p, seen, Targets { targets, depth });
    let targets = targets.unwrap();
    assert_eq!(targets.iter().map(|t| (t.handle, t.resource())).collect::<Vec<_>>(), [(handles[0], Some(color)), (handles[1], Some(other)), (handles[3], None)]);
    assert!(targets[2].described_null() && !targets[0].described_null());
    assert_eq!(depth.map(|d| (d.handle, d.resource())), Some((handles[2], Some(object(0x7200)))));
    expect!(p, seen, ClearColor { target, color, rects });
    assert_eq!((target.handle, target.resource()), (handles[0], Some(object(0x7000))));
    assert_eq!((color, rects), ([0.25, 0.5, 0.75, 1.0], Some(&rects_were[..1])));
    expect!(p, seen, ClearDepth { target, flags, depth, stencil, rects });
    assert_eq!((target.handle, target.resource()), (handles[2], Some(object(0x7200))));
    assert_eq!((flags, depth, stencil, rects), (3, 0.5, 0xFE, Some(&rects_were[..])));
    for want in [(true, 5, 0x20_0000_0040, Some(0x99), None), (false, 6, 0x30_0000_0080, None, Some(77)), (false, 7, 0x40, Some(0x9A), Some(0)), (true, 8, 0x50, None, None)] {
        expect!(p, seen, Table { compute, slot, handle, note, writes });
        let layout = match note {
            TableNote::Fill(filled) => Some(filled.layout),
            TableNote::Version(_) | TableNote::Nothing => None,
        };
        assert_eq!((compute, slot, handle, layout, writes), want);
    }
    assert!(p.next().is_none());

    fixed_kinds(&mut s, &mut seen);
    let records = [[0x21u64, 0x21, resource() as u64, 0x21, 0x21]];
    let groups = [BarrierGroup { kind: 2, count: 1, records: records.as_ptr().cast() }];
    // SAFETY: one group of one buffer record.
    unsafe { s.barrier_groups(1, groups.as_ptr().cast()) };
    let mut p = s.take();
    expect!(p, seen, BarrierGroups { count, groups });
    assert_eq!((count, groups.map(<[_]>::len)), (1, Some(1)));

    let missing: Vec<_> = Kind::ALL.iter().filter(|kind| !seen.contains(kind)).collect();
    assert!(missing.is_empty(), "kinds without a round trip: {missing:?}");
}

/// The round trip of the kinds with a fixed payload.
fn fixed_kinds(s: &mut Stream, mut seen: &mut HashSet<Kind>) {
    let far = 0x7F12_3456_789A_BCDE;
    let (one, two) = (resource(), resource());
    s.push(Topology { topology: 4 });
    s.push(BlendFactor { factor: Some([1.0, 2.0, 3.0, 4.0]) });
    s.push(StencilRef { reference: 0x80 });
    s.push(DepthBounds { min: 0.25, max: 0.75 });
    s.push(QuadMask { mask: far });
    s.push(Pipeline { pipeline: object(0x1230) });
    s.push(RootView { compute: true, slot: 3, address: far, size: 1 << 33 });
    s.push(IndexBuffer { view: Some(IndexView { address: far, size: 6, format: 57 }) });
    s.push(VertexBuffersCleared { start: 1, count: 31 });
    s.push(Draw { vertices: 1, instances: 2, first: 3, first_instance: 4 });
    s.push(DrawIndexed { indices: 1, instances: 2, first: 3, base: -4, first_instance: 5 });
    s.push(Dispatch { x: 1, y: 2, z: 3, threads: true });
    s.push(DispatchMesh { x: 4, y: 5, z: 6 });
    s.push(DispatchMeshIndirect { address: far });
    s.push(ExecuteIndirect { signature: object(0x88), kind: Ok(10), stride: 12, max: 9, address: Some(far), counted: true, counter: Some(8) });
    s.push(ExecuteIndirect { signature: object(0x88), kind: Err(IndirectRefusal::RootArguments), stride: 12, max: 9, address: None, counted: true, counter: None });
    s.push(CopyBuffer { to: far, from: 2, bytes: 1 << 40 });
    s.push(CopyTexture { to: Some(location(one as u64, 0, 5)), at: [1, 2, 3], from: Some(location(two as u64, 1, 512)), source_box: Some([1, 2, 3, 4, 5, 6]) });
    s.push(CopyResource { to: one, from: two });
    s.push(CopyMemory { to: 1, from: far, bytes: 3 });
    s.push(Resolve { to: one, to_sub: 1, from: two, from_sub: 2, format: 28 });
    s.push(BeginQuery { heap: object(0x300), kind: 1, index: 2 });
    s.push(EndQuery { heap: object(0x300), kind: 1, index: 2 });
    s.push(ResolveQueries { heap: object(0x300), kind: 0, first: 1, count: 2, data: far, size: 4096, offset: 8 });
    s.push(WriteValue32 { address: far, value: 7 });
    s.push(WriteValue64 { address: far, value: 1 << 50, flags: 1 });
    s.push(WaitValue { address: far, comparison: 3, reference: 1 << 50, mask: Some(0xFF) });
    s.push(SyncCache { flags: 1, control: 2 });
    s.push(SyncWait { flags: 3, control: 4 });
    s.push(Phase { name: Some("shadows") });
    s.push(Fail { fault: RecordFault::MissingColor { slot: 3 } });
    s.push(Close {});
    s.push(Epoch { number: far });

    let mut p = s.take();
    assert_eq!({ expect!(p, seen, Topology).topology }, 4);
    assert_eq!({ expect!(p, seen, BlendFactor).factor }, Some([1.0, 2.0, 3.0, 4.0]));
    assert_eq!({ expect!(p, seen, StencilRef).reference }, 0x80);
    let DepthBounds { min, max } = expect!(p, seen, DepthBounds);
    assert_eq!((min, max), (0.25, 0.75));
    assert_eq!({ expect!(p, seen, QuadMask).mask }, far);
    assert_eq!({ expect!(p, seen, Pipeline).pipeline }, object(0x1230));
    let RootView { compute, slot, address, size } = expect!(p, seen, RootView);
    assert_eq!((compute, slot, address, size), (true, 3, far, 1 << 33));
    assert_eq!({ expect!(p, seen, IndexBuffer).view }, Some(IndexView { address: far, size: 6, format: 57 }));
    let VertexBuffersCleared { start, count } = expect!(p, seen, VertexBuffersCleared);
    assert_eq!((start, count), (1, 31));
    let Draw { vertices, instances, first, first_instance } = expect!(p, seen, Draw);
    assert_eq!((vertices, instances, first, first_instance), (1, 2, 3, 4));
    let DrawIndexed { indices, instances, first, base, first_instance } = expect!(p, seen, DrawIndexed);
    assert_eq!((indices, instances, first, base, first_instance), (1, 2, 3, -4, 5));
    let Dispatch { x, y, z, threads } = expect!(p, seen, Dispatch);
    assert_eq!((x, y, z, threads), (1, 2, 3, true));
    let DispatchMesh { x, y, z } = expect!(p, seen, DispatchMesh);
    assert_eq!((x, y, z), (4, 5, 6));
    assert_eq!({ expect!(p, seen, DispatchMeshIndirect).address }, far);
    for (want_kind, want_address, want_counter) in [(Ok(10), Some(far), Some(8)), (Err(IndirectRefusal::RootArguments), None, None)] {
        let ExecuteIndirect { signature, kind, stride, max, address, counted, counter } = expect!(p, seen, ExecuteIndirect);
        assert_eq!((signature, kind, stride, max), (object(0x88), want_kind, 12, 9));
        assert_eq!((address, counted, counter), (want_address, true, want_counter));
    }
    let CopyBuffer { to, from, bytes } = expect!(p, seen, CopyBuffer);
    assert_eq!((to, from, bytes), (far, 2, 1 << 40));
    let CopyTexture { to, at, from, source_box } = expect!(p, seen, CopyTexture);
    assert_eq!((located(to), at), (located(Some(location(one as u64, 0, 5))), [1, 2, 3]));
    assert_eq!((located(from), source_box), (located(Some(location(two as u64, 1, 512))), Some([1, 2, 3, 4, 5, 6])));
    let CopyResource { to, from } = expect!(p, seen, CopyResource);
    assert_eq!((to, from), (one, two));
    let CopyMemory { to, from, bytes } = expect!(p, seen, CopyMemory);
    assert_eq!((to, from, bytes), (1, far, 3));
    let Resolve { to, to_sub, from, from_sub, format } = expect!(p, seen, Resolve);
    assert_eq!((to, to_sub, from, from_sub, format), (one, 1, two, 2, 28));
    let BeginQuery { heap, kind, index } = expect!(p, seen, BeginQuery);
    assert_eq!((heap, kind, index), (object(0x300), 1, 2));
    let EndQuery { heap, kind, index } = expect!(p, seen, EndQuery);
    assert_eq!((heap, kind, index), (object(0x300), 1, 2));
    let ResolveQueries { heap, kind, first, count, data, size, offset } = expect!(p, seen, ResolveQueries);
    assert_eq!((heap, kind, first, count, data, size, offset), (object(0x300), 0, 1, 2, far, 4096, 8));
    let WriteValue32 { address, value } = expect!(p, seen, WriteValue32);
    assert_eq!((address, value), (far, 7));
    let WriteValue64 { address, value, flags } = expect!(p, seen, WriteValue64);
    assert_eq!((address, value, flags), (far, 1 << 50, 1));
    let WaitValue { address, comparison, reference, mask } = expect!(p, seen, WaitValue);
    assert_eq!((address, comparison, reference, mask), (far, 3, 1 << 50, Some(0xFF)));
    let SyncCache { flags, control } = expect!(p, seen, SyncCache);
    assert_eq!((flags, control), (1, 2));
    let SyncWait { flags, control } = expect!(p, seen, SyncWait);
    assert_eq!((flags, control), (3, 4));
    assert_eq!({ expect!(p, seen, Phase).name }, Some("shadows"));
    assert_eq!({ expect!(p, seen, Fail).fault }, RecordFault::MissingColor { slot: 3 });
    let Close {} = expect!(p, seen, Close);
    assert_eq!({ expect!(p, seen, Epoch).number }, far);
    assert!(p.next().is_none());
}

#[test]
fn a_null_argument_stays_apart_from_an_empty_one() {
    let mut s = Stream::new();
    for some in [false, true] {
        s.viewports(some.then_some(&[]));
        s.scissors(some.then_some(&[]));
        s.heaps(some.then_some(&[]));
        s.barriers(some.then_some(&[]));
        s.constants(true, 1, 2, some.then_some(&[]));
        s.targets(some.then_some(&[]), some.then_some(TargetRef::default()));
        s.clear_color(TargetRef::default(), [0.0; 4], some.then_some(&[]));
        s.clear_depth(TargetRef::default(), 1, 0.0, 0, some.then_some(&[]));
        let group = BarrierGroup { kind: 2, count: 0, records: std::ptr::null() };
        // SAFETY: null, or no groups.
        unsafe { s.barrier_groups(0, if some { (&raw const group).cast() } else { std::ptr::null() }) };
        s.push(BlendFactor { factor: some.then_some([0.0; 4]) });
        s.push(IndexBuffer { view: some.then_some(IndexView::default()) });
        s.push(CopyTexture { to: some.then_some(location(0, 0, 0)), at: [0; 3], from: some.then_some(location(0, 0, 0)), source_box: some.then_some([0; 6]) });
        s.push(Phase { name: some.then_some("") });
        s.push(WaitValue { address: 0, comparison: 0, reference: 0, mask: some.then_some(0) });
        s.table(true, 0, 0, TableNote::Nothing, some.then_some(0));
    }
    let mut p = s.take();
    for some in [false, true] {
        for _ in 0..15 {
            let packet = p.next().expect("a packet");
            let kind = packet.kind();
            let given = match packet {
                Packet::Viewports { viewports } => vec![viewports.is_some()],
                Packet::Scissors { rects } | Packet::ClearColor { rects, .. } | Packet::ClearDepth { rects, .. } => vec![rects.is_some()],
                Packet::Heaps { heaps } => vec![heaps.is_some()],
                Packet::Barriers { barriers } => vec![barriers.is_some()],
                Packet::Constants { values, .. } => vec![values.is_some()],
                Packet::Targets { targets, depth } => vec![targets.is_some(), depth.is_some()],
                Packet::BarrierGroups { groups, .. } => vec![groups.is_some()],
                Packet::BlendFactor(&BlendFactor { factor }) => vec![factor.is_some()],
                Packet::IndexBuffer(&IndexBuffer { view }) => vec![view.is_some()],
                Packet::CopyTexture(&CopyTexture { to, from, source_box, .. }) => vec![to.is_some(), from.is_some(), source_box.is_some()],
                Packet::Phase(&Phase { name }) => vec![name.is_some()],
                Packet::WaitValue(&WaitValue { mask, .. }) => vec![mask.is_some()],
                Packet::Table { writes, .. } => vec![writes.is_some()],
                _ => panic!("a {kind:?} packet"),
            };
            assert!(given.iter().all(|&g| g == some), "{kind:?}: {given:?}, given {some}");
        }
    }
    assert!(p.next().is_none());

    let numbers = [1, 2];
    // SAFETY: null, and arrays of the counts named.
    unsafe {
        assert_eq!(given(std::ptr::null::<u32>(), 2), None);
        assert_eq!(given(numbers.as_ptr(), 0), Some(&[][..]));
        assert_eq!(given(numbers.as_ptr(), 2), Some(&numbers[..]));
    }
}

/// A buffer barrier record: sync, access, resource, offset, size.
fn buffer_record(sync: [u32; 2], access: [u32; 2], resource: This) -> [u64; 5] {
    let pair = |[a, b]: [u32; 2]| u64::from(a) | u64::from(b) << 32;
    [pair(sync), pair(access), resource as u64, 0, u64::MAX]
}

fn read_groups(count: u32, groups: *const u8) -> crate::barriers::Read {
    let mut read = crate::barriers::Read::default();
    crate::barriers::read(count, groups, &mut read);
    read
}

/// The groups' start in the stream, as `barriers::read` takes it.
fn start(groups: Option<&[BarrierGroup]>) -> *const u8 {
    groups.map_or(std::ptr::null(), |groups| groups.as_ptr().cast())
}

#[test]
fn barrier_groups_read_from_the_stream_say_what_the_titles_say() {
    use crate::barriers::{ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, SYNC_ALL_SHADING, SYNC_COPY};
    let records: Vec<[u64; 5]> = (0..MOST_RECORDS as usize + 1)
        .map(|i| buffer_record([SYNC_COPY, if i % 2 == 0 { SYNC_COPY } else { SYNC_ALL_SHADING }], [ACCESS_COPY_DEST, ACCESS_COPY_SOURCE], std::ptr::null()))
        .collect();
    let group = |kind, count, records: &[[u64; 5]]| BarrierGroup { kind, count, records: records.as_ptr().cast() };
    let mut groups = vec![
        group(2, 3, &records[1..]),
        group(2, 0, &records),
        group(2, 1, &records[2..]),
        group(7, 2, &records),
        group(2, MOST_RECORDS, &records),
        group(2, MOST_RECORDS + 1, &records),
        BarrierGroup { kind: 2, count: 4, records: std::ptr::null() },
        group(2, 2, &records[3..]),
    ];
    let count = groups.len() as u32;
    let want = read_groups(count, groups.as_ptr().cast());
    assert_eq!(want.kept.len(), 3 + 1 + 1 + 1 + MOST_RECORDS as usize + 1 + 1 + 2);

    let mut s = Stream::new();
    // SAFETY: the groups above; those that name more or less than their records are not followed.
    unsafe { s.barrier_groups(count, groups.as_ptr().cast()) };
    let mut records = records;
    records.fill([0; 5]);
    groups.fill(BarrierGroup { kind: 0, count: 0, records: std::ptr::null() });
    let mut p = s.take();
    let Some(Packet::BarrierGroups { count: read_count, groups }) = p.next() else { panic!("no groups") };
    assert_eq!(read_count, count);
    assert_eq!(groups.unwrap().iter().map(|g| (g.kind, g.count)).collect::<Vec<_>>()[3..6], [(7, 2), (2, MOST_RECORDS), (2, MOST_RECORDS + 1)]);
    let read = read_groups(read_count, start(groups));
    assert_eq!((read.kept, read.dropped, read.orders_indirect), (want.kept, want.dropped, want.orders_indirect));
}

#[test]
fn texture_records_name_the_same_textures_from_the_stream() {
    let texture = |address: u64, id| {
        let mut desc = [0u32; 14];
        (desc[0], desc[2], desc[4], desc[6], desc[7], desc[8], desc[9]) = (3, 0x1_0000, 64, 64, 1 | 1 << 16, 28, 1);
        crate::resource::test_hosted_texture(address, &desc, ImageId::from_parts(id, 1))
    };
    let textures = [texture(0x9400_0000, 8951), texture(0x9410_0000, 8952), texture(0x9420_0000, 8953)];
    // sync, access, layout, resource, six words of range, flags
    let records: Vec<[u64; 8]> = textures.iter().map(|t| [0, 0, 0, t.this() as u64, u64::from(u32::MAX), 0, 0, 0]).collect();
    let groups = [
        BarrierGroup { kind: 1, count: 2, records: records.as_ptr().cast() },
        BarrierGroup { kind: 1, count: 1, records: records[2..].as_ptr().cast() },
    ];
    let want = crate::barriers::named(2, groups.as_ptr().cast());
    assert_eq!(want.len(), 3);
    let mut s = Stream::new();
    // SAFETY: the two groups above.
    unsafe { s.barrier_groups(2, groups.as_ptr().cast()) };
    drop(records);
    let mut p = s.take();
    let Some(Packet::BarrierGroups { count, groups }) = p.next() else { panic!("no groups") };
    assert_eq!(crate::barriers::named(count, start(groups)), want);
}

#[test]
fn the_most_groups_with_the_most_records_fit_one_packet_and_more_groups_come_without_them() {
    let texture: Vec<[u64; 8]> = (0..u64::from(MOST_RECORDS)).map(|i| std::array::from_fn(|k| i * 8 + k as u64)).collect();
    let buffer: Vec<[u64; 5]> = (0..u64::from(MOST_RECORDS)).map(|i| std::array::from_fn(|k| if k == 2 { 0 } else { !(i * 5 + k as u64) })).collect();
    let group = |i: u32| {
        let records = if i % 2 == 0 { texture.as_ptr().cast() } else { buffer.as_ptr().cast() };
        BarrierGroup { kind: 1 + i % 2, count: MOST_RECORDS, records }
    };
    let groups: Vec<_> = (0..MOST_GROUPS + 1).map(group).collect();
    let mut s = Stream::new();
    s.push(Topology { topology: 1 });
    // SAFETY: that many groups of that many records.
    unsafe {
        s.barrier_groups(MOST_GROUPS, groups.as_ptr().cast());
        s.barrier_groups(MOST_GROUPS + 1, groups.as_ptr().cast());
    }
    s.push(Topology { topology: 2 });
    let mut p = s.take();
    assert!(matches!(p.next(), Some(Packet::Topology(_))));
    let Some(Packet::BarrierGroups { count: MOST_GROUPS, groups: Some(read) }) = p.next() else { panic!("no groups") };
    assert_eq!(read.len(), MOST_GROUPS as usize);
    for (i, group) in read.iter().enumerate() {
        let want = if i % 2 == 0 { texture.as_flattened() } else { buffer.as_flattened() };
        assert!(!std::ptr::eq(group.records, want.as_ptr()));
        // SAFETY: the group's records in the stream.
        assert_eq!(unsafe { std::slice::from_raw_parts(group.records, want.len()) }, want, "group {i}");
    }
    let Some(Packet::BarrierGroups { count, groups: None }) = p.next() else { panic!("groups past the limit") };
    assert_eq!(count, MOST_GROUPS + 1);
    assert_eq!(read_groups(count, std::ptr::null()).kept, [crate::barriers::FULL], "as the title's own call of that many");
    assert!(matches!(p.next(), Some(Packet::Topology(_))));
    assert!(p.next().is_none());
}

/// The words a call adds to a stream that holds one packet.
fn words(append: impl Fn(&mut Stream)) -> usize {
    let mut s = Stream::new();
    s.push(Topology { topology: 0 });
    let before = s.words();
    append(&mut s);
    s.words() - before
}

#[test]
fn sizes_of_the_common_packets() {
    let view = VertexView::default();
    let target = TargetRef::default();
    let sizes = [
        ("constant view", words(|s| s.push(RootView { compute: false, slot: 0, address: 0, size: 0 })), 8),
        ("table with a note", words(|s| s.table(false, 0, 0, TableNote::Fill(crate::tablefill::Filled { layout: 1, says: 7 }), None)), 8),
        ("persistent table", words(|s| s.table(false, 0, 0, TableNote::Nothing, Some(1))), 8),
        ("one constant", words(|s| s.constants(false, 0, 0, Some(&[1]))), 6),
        ("16 constants", words(|s| s.constants(false, 0, 0, Some(&[1; 16]))), 22),
        ("pipeline", words(|s| s.push(Pipeline { pipeline: std::ptr::null() })), 4),
        ("2 vertex buffers", words(|s| s.vertex_buffers(0, &[view; 2])), 12),
        ("index buffer", words(|s| s.push(IndexBuffer { view: None })), 8),
        ("indexed draw", words(|s| s.push(DrawIndexed { indices: 0, instances: 0, first: 0, base: 0, first_instance: 0 })), 6),
        ("dispatch", words(|s| s.push(Dispatch { x: 0, y: 0, z: 0, threads: false })), 6),
        ("4 targets and depth", words(|s| s.targets(Some(&[target; 4]), Some(target))), 74),
    ];
    for (name, words, most) in sizes {
        println!("packet size: {name} {} bytes", 4 * words);
        assert!(words <= most, "{name}: {words} words, expected at most {most}");
    }
}

#[test]
fn time_of_append_and_read_is_printed() {
    const DRAWS: u32 = 2000;
    const ROUNDS: u32 = 100;
    const EACH: u32 = 8;
    let views = [VertexView { address: 1, size: 2, stride: 3 }; 2];
    let constants = [1u32; 8];
    let stream = std::sync::Mutex::new(Stream::new());
    let [mut appending, mut reading] = [std::time::Duration::MAX; 2];
    let mut sum = 0u64;
    for _ in 0..ROUNDS {
        let started = Instant::now();
        let s = || stream.lock().unwrap();
        for i in 0..DRAWS {
            let at = u64::from(std::hint::black_box(i)) << 8;
            s().push(RootView { compute: false, slot: 1, address: at, size: 0 });
            s().push(RootView { compute: false, slot: 2, address: at, size: 256 });
            s().table(false, 3, at, TableNote::Fill(crate::tablefill::Filled { layout: at + 1, says: 7 }), None);
            s().table(false, 4, at, TableNote::Nothing, Some(at));
            s().constants(false, 5, 0, Some(&constants));
            s().vertex_buffers(0, &views);
            s().push(IndexBuffer { view: Some(IndexView { address: at, size: 1, format: 57 }) });
            s().push(DrawIndexed { indices: i, instances: 1, first: 0, base: 0, first_instance: 0 });
        }
        appending = appending.min(started.elapsed());
        let mut packets = s().take();
        let started = Instant::now();
        while let Some(packet) = packets.next() {
            sum += match packet {
                Packet::RootView(view) => view.address,
                Packet::Table { handle, note, writes, .. } => handle + u64::from(matches!(note, TableNote::Fill(_))) + writes.unwrap_or(0),
                Packet::Constants { values, .. } => values.map_or(0, |v| u64::from(v[7])),
                Packet::VertexBuffers { views, .. } => views[1].address,
                Packet::IndexBuffer(buffer) => { buffer.view }.map_or(0, |v| v.address),
                Packet::DrawIndexed(draw) => u64::from(draw.indices),
                _ => panic!("another packet"),
            };
        }
        reading = reading.min(started.elapsed());
    }
    assert!(sum > 0);
    let packets = f64::from(DRAWS * EACH);
    println!(
        "packets: {:.1} ns to append (with the stream's lock), {:.1} ns to read, best of {ROUNDS} lists, optimised: {}",
        appending.as_nanos() as f64 / packets,
        reading.as_nanos() as f64 / packets,
        !cfg!(debug_assertions)
    );
}

#[test]
fn every_address_and_buffer_that_a_packet_hands_to_a_run_is_a_name() {
    use super::names::of;
    use crate::list::named::Name::{self, At, In};
    let (one, two) = (resource(), resource());
    let names = |packet: Packet<'_>| {
        let mut names: Vec<Name> = Vec::new();
        of(&packet, |name| names.push(name));
        names
    };
    let view = |address| VertexView { address, size: 1, stride: 1 };
    assert_eq!(names(RootView { compute: true, slot: 0, address: 7, size: 0 }.packet()), [At(7)]);
    assert_eq!(names(IndexBuffer { view: Some(IndexView { address: 7, size: 6, format: 57 }) }.packet()), [At(7)]);
    assert_eq!(names(Packet::VertexBuffers { start: 1, views: &[view(7), view(8)] }), [At(7), At(8)]);
    assert_eq!(names(DispatchMeshIndirect { address: 7 }.packet()), [At(7)]);
    assert_eq!(names(ExecuteIndirect { signature: std::ptr::null(), kind: Ok(1), stride: 4, max: 1, address: Some(7), counted: true, counter: Some(8) }.packet()), [At(7), At(8)]);
    assert_eq!(names(CopyBuffer { to: 7, from: 8, bytes: 1 }.packet()), [At(7), At(8)]);
    assert_eq!(names(CopyMemory { to: 7, from: 8, bytes: 1 }.packet()), [At(7), At(8)]);
    assert_eq!(names(CopyTexture { to: Some(location(one as u64, 0, 5)), at: [0; 3], from: Some(location(two as u64, 1, 512)), source_box: None }.packet()), [In(one, 0), In(two, 512)]);
    assert_eq!(names(CopyResource { to: one, from: two }.packet()), [In(one, 0), In(two, 0)]);
    assert_eq!(names(Resolve { to: one, to_sub: 0, from: two, from_sub: 0, format: 28 }.packet()), [In(one, 0), In(two, 0)]);
    assert_eq!(names(ResolveQueries { heap: std::ptr::null(), kind: 0, first: 0, count: 1, data: 64, size: 64, offset: 8 }.packet()), [At(64), At(72)]);
    assert_eq!(names(WriteValue32 { address: 7, value: 0 }.packet()), [At(7)]);
    assert_eq!(names(WriteValue64 { address: 7, value: 0, flags: 0 }.packet()), [At(7)]);
    assert_eq!(names(WaitValue { address: 7, comparison: 0, reference: 0, mask: None }.packet()), [At(7)]);
    // SAFETY: a barrier is 32 bytes without padding.
    let barriers: [Barrier; 2] = unsafe { std::mem::transmute([[0u64, one as u64, 1 << 32, 4], [1, one as u64, two as u64, 0]]) };
    let null = std::ptr::null();
    assert_eq!(names(Packet::Barriers { barriers: Some(&barriers) }), [In(one, 0), In(null, 0), In(one, 0), In(two, 0)], "the states of a transition are no resource");
    let records = [[0u64, 0, one as u64, 24, 8], [0, 0, two as u64, 0, 8]];
    let group = |kind, count| BarrierGroup { kind, count, records: records.as_ptr().cast() };
    assert_eq!(names(Packet::BarrierGroups { count: 2, groups: Some(&[group(2, 2), group(1, 1)]) }), [In(one, 24), In(two, 0)], "of buffers alone");
}
