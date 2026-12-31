//! What each packet holds, by kind: how a list method appends it and what a reader gets.
//!
//! The payload is what the title passed, read at the call: arrays whole, a null array apart from an empty one, target views as the records behind their handles. Packets with a fixed payload are appended with [`Stream::push`], the others with the method of their name.

use vesuvite_gpu_abi::{Rect, Viewport};

use super::stream::{Fields, Payload, Plain, Stream, Why, words_of};
use crate::descriptor::TargetRef;
use crate::descriptor::cardrec::TableNote;
use crate::draw::{IndexView, VertexView};
use crate::host::RecordFault;
use crate::list::{Barrier, CopyLocation, IndirectRefusal};
use crate::object::This;

/// A packet whose payload is one value.
pub(crate) trait Fixed: Plain {
    fn packet(&self) -> Packet<'_>;
}

macro_rules! kinds {
    (
        fixed { $($(#[$about:meta])* $fixed:ident = $number:literal { $($(#[$what:meta])* $field:ident: $type:ty),* $(,)? })* }
        read { $($(#[$sized_about:meta])* $sized:ident = $sized_number:literal { $($(#[$sized_what:meta])* $sized_field:ident: $sized_type:ty),* $(,)? } by $read:path;)* }
    ) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[repr(u8)]
        pub(crate) enum Kind {
            /// A word that brings the next payload to an even word: skipped.
            Pad = 0,
            $($fixed = $number,)*
            $($sized = $sized_number,)*
        }

        impl Kind {
            /// Every kind a reader is given.
            #[cfg(test)]
            pub(crate) const ALL: &[Kind] = &[$(Kind::$fixed,)* $(Kind::$sized,)*];

            pub(super) const fn of(number: u8) -> Option<Self> {
                match number {
                    0 => Some(Kind::Pad),
                    $($number => Some(Kind::$fixed),)*
                    $($sized_number => Some(Kind::$sized),)*
                    _ => None,
                }
            }
        }

        $(
            $(#[$about])*
            #[repr(C, packed(4))]
            #[derive(Clone, Copy)]
            pub(crate) struct $fixed { $($(#[$what])* pub(crate) $field: $type),* }
            // SAFETY: made of plain values, aligned to 4 bytes.
            unsafe impl Plain for $fixed {}
            impl Fixed for $fixed {
                #[inline(always)]
                fn packet(&self) -> Packet<'_> { Packet::$fixed(self) }
            }
        )*

        /// One call of the title's, its arrays in the stream.
        pub(crate) enum Packet<'a> {
            $($(#[$about])* $fixed(&'a $fixed),)*
            $($(#[$sized_about])* $sized { $($(#[$sized_what])* $sized_field: $sized_type),* },)*
        }

        impl<'a> Packet<'a> {
            #[inline(always)]
            pub(crate) fn kind(&self) -> Kind {
                match self {
                    $(Packet::$fixed(..) => Kind::$fixed,)*
                    $(Packet::$sized { .. } => Kind::$sized,)*
                }
            }

            /// The packet of `kind` whose payload is `fields`; its table note is taken out of `notes`.
            #[inline]
            pub(super) fn read(kind: Kind, fields: &mut Fields<'a>, notes: &mut [Option<TableNote>]) -> Result<Self, Why> {
                match kind {
                    Kind::Pad => Err("a pad word is no packet"),
                    $(Kind::$fixed => fields.one().map(Packet::$fixed),)*
                    $(Kind::$sized => $read(fields, notes),)*
                }
            }
        }
    };
}

kinds! {
    fixed {
        /// `IASetPrimitiveTopology`.
        Topology = 1 { topology: u32 }
        /// `OMSetBlendFactor`.
        BlendFactor = 2 { factor: Option<[f32; 4]> }
        /// `OMSetStencilRef`.
        StencilRef = 3 { reference: u32 }
        /// Slot 68, the depth bounds.
        DepthBounds = 4 { min: f32, max: f32 }
        /// Slot 142 of newer lists, the quad sample mask: stands until the next [`Pipeline`].
        QuadMask = 5 { mask: u64 }
        /// `SetPipelineState`, and the pipeline of a reset.
        Pipeline = 6 { pipeline: This }
        /// `Set*RootConstantBufferView`, `Set*RootShaderResourceView` and `Set*RootUnorderedAccessView`.
        RootView = 7 {
            compute: bool,
            slot: u32,
            address: u64,
            /// What `rootsize::bound` gave on the title's thread; 0: none, and always for a constant view.
            size: u64,
        }
        /// `IASetIndexBuffer`; null unbinds.
        IndexBuffer = 8 { view: Option<IndexView> }
        /// `IASetVertexBuffers` with a null array: `count` slots from `start` are cleared.
        VertexBuffersCleared = 9 { start: u32, count: u32 }
        /// `DrawInstanced`.
        Draw = 10 { vertices: u32, instances: u32, first: u32, first_instance: u32 }
        /// `DrawIndexedInstanced`.
        DrawIndexed = 11 { indices: u32, instances: u32, first: u32, base: i32, first_instance: u32 }
        /// `Dispatch` and `DispatchX`; `threads`: x, y and z count threads.
        Dispatch = 12 { x: u32, y: u32, z: u32, threads: bool }
        /// `DispatchMesh` and a direct `DispatchMeshX`.
        DispatchMesh = 13 { x: u32, y: u32, z: u32 }
        /// `DispatchMeshX` with its group counts at `address`.
        DispatchMeshIndirect = 14 { address: u64 }
        /// `ExecuteIndirect`, everything resolved at the call.
        ExecuteIndirect = 15 {
            /// Only for the line of a refusal.
            signature: This,
            /// What a record runs as, or why the signature cannot run.
            kind: Result<u32, IndirectRefusal>,
            stride: u32,
            max: u32,
            /// The first record, if the arguments are in a buffer.
            address: Option<u64>,
            /// Whether the title named a count buffer, and the count's address if it is one.
            counted: bool,
            counter: Option<u64>,
        }
        /// `CopyBufferRegion`, both sides resolved at the call.
        CopyBuffer = 16 { to: u64, from: u64, bytes: u64 }
        /// `CopyTextureRegion` and its X form; a null location is a missing resource.
        CopyTexture = 17 { to: Option<CopyLocation>, at: [u32; 3], from: Option<CopyLocation>, source_box: Option<[u32; 6]> }
        /// `CopyResource` and its X form.
        CopyResource = 18 { to: This, from: This }
        /// `CopyMemoryToMemoryX`.
        CopyMemory = 19 { to: u64, from: u64, bytes: u64 }
        /// `ResolveSubresource`.
        Resolve = 20 { to: This, to_sub: u32, from: This, from_sub: u32, format: u32 }
        /// `BeginQuery`.
        BeginQuery = 21 { heap: This, kind: u32, index: u32 }
        /// `EndQuery`.
        EndQuery = 22 { heap: This, kind: u32, index: u32 }
        /// `ResolveQueryData` into the buffer of `size` bytes at `data`.
        ResolveQueries = 23 { heap: This, kind: u32, first: u32, count: u32, data: u64, size: u64, offset: u64 }
        /// The value write of 32 bits.
        WriteValue32 = 24 { address: u64, value: u32 }
        /// The value write of 64 bits; `flags` can ask for a clock instead.
        WriteValue64 = 25 { address: u64, value: u64, flags: u32 }
        /// The value wait; `mask` with the 32-bit form only.
        WaitValue = 26 { address: u64, comparison: u32, reference: u64, mask: Option<u32> }
        /// The pipeline sync that acts on the caches: listed in diagnostics builds, records nothing.
        SyncCache = 27 { flags: u32, control: u32 }
        /// The pipeline sync that waits for earlier work.
        SyncWait = 28 { flags: u32, control: u32 }
        /// `cardzones::title_records`: what the title records from here on.
        Phase = 29 { name: Option<&'static str> }
        /// A call whose arguments the method had to refuse: the recording is poisoned here.
        Fail = 30 { fault: RecordFault }
        /// `Close`: the last packet of a recording.
        Close = 31 {}
        /// The number of the last change ([`crate::list::asof`]) before the packets from here on.
        Epoch = 32 { number: u64 }
    }
    read {
        /// `RSSetViewports`.
        Viewports = 64 { viewports: Option<&'a [Viewport]> } by viewports;
        /// `RSSetScissorRects`.
        Scissors = 65 { rects: Option<&'a [Rect]> } by scissors;
        /// `SetDescriptorHeaps`.
        Heaps = 66 { heaps: Option<&'a [This]> } by heaps;
        /// `Set*RootDescriptorTable`.
        Table = 67 {
            compute: bool,
            slot: u32,
            handle: u64,
            note: TableNote,
            /// The writes into the persistent table at `handle` so far; `None`: no persistent table.
            writes: Option<u64>,
        } by table;
        /// `Set*Root32BitConstant` and `Set*Root32BitConstants`.
        Constants = 68 { compute: bool, slot: u32, offset: u32, values: Option<&'a [u32]> } by constants;
        /// `IASetVertexBuffers`; a null array is [`VertexBuffersCleared`].
        VertexBuffers = 69 { start: u32, views: &'a [VertexView] } by vertex_buffers;
        /// `OMSetRenderTargets`, the views as recorded at the call.
        Targets = 70 { targets: Option<&'a [TargetRef]>, depth: Option<&'a TargetRef> } by targets;
        /// `ClearRenderTargetView`, the view as recorded at the call.
        ClearColor = 71 { target: &'a TargetRef, color: [f32; 4], rects: Option<&'a [Rect]> } by clear_color;
        /// `ClearDepthStencilView`, the view as recorded at the call.
        ClearDepth = 72 { target: &'a TargetRef, flags: u32, depth: f32, stencil: u8, rects: Option<&'a [Rect]> } by clear_depth;
        /// `ResourceBarrier`.
        Barriers = 73 { barriers: Option<&'a [Barrier]> } by barriers;
        /// The enhanced barriers.
        BarrierGroups = 74 {
            /// The title's count; more than [`MOST_GROUPS`] come without the groups.
            count: u32,
            groups: Option<&'a [BarrierGroup]>,
        } by barrier_groups;
    }
}

/// A title's barrier group (`D3D12_BARRIER_GROUP`), its records in the stream behind the groups. A group `barriers::read` cannot read has none.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct BarrierGroup {
    pub(crate) kind: u32,
    pub(crate) count: u32,
    pub(crate) records: *const u64,
}
const _: () = assert!(size_of::<BarrierGroup>() == 16);

/// The limits and record sizes of `barriers::read`, held against it by the tests.
pub(super) const MOST_GROUPS: u32 = 256;
pub(super) const MOST_RECORDS: u32 = 1024;
const GROUP_TEXTURE: u32 = 1;
const GROUP_BUFFER: u32 = 2;

impl BarrierGroup {
    /// The words of 8 bytes a readable group's records take.
    fn record_words(&self) -> Option<usize> {
        let one = match self.kind {
            GROUP_BUFFER => 40 / 8,
            GROUP_TEXTURE => 64 / 8,
            _ => return None,
        };
        (!self.records.is_null() && (1..=MOST_RECORDS).contains(&self.count)).then(|| self.count as usize * one)
    }

    /// The buffers that a readable group's records name, each with the offset in it.
    pub(super) fn buffers(&self) -> impl Iterator<Item = (This, u64)> {
        let words = self.record_words().filter(|_| self.kind == GROUP_BUFFER).unwrap_or(0);
        // SAFETY: as many words as the group's records take, at the title's address or behind the packet. The resource is the third word, its offset the fourth (`barriers::BufferRecord`).
        let records = if words == 0 { &[] } else { unsafe { std::slice::from_raw_parts(self.records, words) } };
        records.chunks_exact(40 / 8).map(|record| (record[2] as usize as This, record[3]))
    }
}

macro_rules! plain {
    ($($type:ty),* $(,)?) => { $(
        // SAFETY: plain values with no destructor, aligned to at most 8 bytes.
        unsafe impl Plain for $type {}
    )* };
}
plain!(u32, u64, f32, [u32; 2], [f32; 4], This, Viewport, Rect, VertexView, TargetRef, Barrier, BarrierGroup);

/// The `count` items a title passes at `items`; `None` for a null array.
///
/// # Safety
/// `items` is null or the title's array of `count` items, which lives as long as `'a`.
pub(crate) unsafe fn given<'a, T>(items: *const T, count: u32) -> Option<&'a [T]> {
    // SAFETY: the caller's promise.
    (!items.is_null()).then(|| unsafe { std::slice::from_raw_parts(items, count as usize) })
}

/// The count of a null array.
const NULL: u32 = u32::MAX;

/// The words [`put_array`] takes: a word of the kind's own, the count, the items.
const fn array_words<T: Plain>(items: Option<&[T]>) -> usize {
    2 + match items {
        Some(items) => size_of_val(items) / 4,
        None => 0,
    }
}

/// Writes `beside`, the count of `items` and the items, which begin at 8 bytes if `beside` does.
#[inline]
fn put_array<T: Plain>(to: &mut Payload<'_>, beside: u32, items: Option<&[T]>) {
    let count = items.map_or(NULL, |items| u32::try_from(items.len()).ok().filter(|&n| n != NULL).expect("an array of the title's counts under 32 bits"));
    to.put([beside, count]);
    to.put_all(items.unwrap_or(&[]));
}

#[inline]
fn array<'a, T: Plain>(from: &mut Fields<'a>) -> Result<(u32, Option<&'a [T]>), Why> {
    let &[beside, count] = from.one::<[u32; 2]>()?;
    let items = if count == NULL { None } else { Some(from.all(count as usize)?) };
    Ok((beside, items))
}

impl Stream {
    #[inline]
    pub(crate) fn push<T: Fixed>(&mut self, packet: T) {
        self.append(&packet.packet(), words_of::<T>()).put(packet);
    }

    #[inline]
    fn push_array<T: Plain>(&mut self, packet: &Packet<'_>, items: Option<&[T]>) {
        put_array(&mut self.append(packet, array_words(items)), 0, items);
    }

    pub(crate) fn viewports(&mut self, viewports: Option<&[Viewport]>) {
        self.push_array(&Packet::Viewports { viewports }, viewports);
    }

    pub(crate) fn scissors(&mut self, rects: Option<&[Rect]>) {
        self.push_array(&Packet::Scissors { rects }, rects);
    }

    pub(crate) fn heaps(&mut self, heaps: Option<&[This]>) {
        self.push_array(&Packet::Heaps { heaps }, heaps);
    }

    pub(crate) fn barriers(&mut self, barriers: Option<&[Barrier]>) {
        self.push_array(&Packet::Barriers { barriers }, barriers);
    }

    /// `note` is what `cardrec::note` gave on the title's thread, `writes` what `tablefill::writes` says of the persistent table at `handle`, if one is there.
    #[inline]
    pub(crate) fn table(&mut self, compute: bool, slot: u32, handle: u64, note: TableNote, writes: Option<u64>) {
        let packet = Packet::Table { compute, slot, handle, note: TableNote::Nothing, writes };
        let words = 4 + if writes.is_some() { 2 } else { 0 };
        let flags = u32::from(compute) * COMPUTE | if writes.is_some() { WRITES } else { 0 };
        let mut to = match note {
            TableNote::Nothing => {
                let mut to = self.append(&packet, words);
                to.put([flags, slot]);
                to.put(handle);
                to
            }
            note => {
                let (mut to, place) = self.append_with(&packet, words + 2, note);
                to.put([flags | NOTE, slot]);
                to.put(handle);
                to.put([place, 0]);
                to
            }
        };
        if let Some(writes) = writes {
            to.put(writes);
        }
    }

    #[inline]
    pub(crate) fn constants(&mut self, compute: bool, slot: u32, offset: u32, values: Option<&[u32]>) {
        let mut to = self.append(&Packet::Constants { compute, slot, offset, values }, 2 + array_words(values));
        to.put([slot, offset]);
        put_array(&mut to, u32::from(compute), values);
    }

    #[inline]
    pub(crate) fn vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        put_array(&mut self.append(&Packet::VertexBuffers { start, views }, array_words(Some(views))), start, Some(views));
    }

    pub(crate) fn targets(&mut self, targets: Option<&[TargetRef]>, depth: Option<TargetRef>) {
        let depth_words = if depth.is_some() { words_of::<TargetRef>() } else { 0 };
        let mut to = self.append(&Packet::Targets { targets, depth: depth.as_ref() }, array_words(targets) + depth_words);
        put_array(&mut to, u32::from(depth.is_some()), targets);
        if let Some(depth) = depth {
            to.put(depth);
        }
    }

    pub(crate) fn clear_color(&mut self, target: TargetRef, color: [f32; 4], rects: Option<&[Rect]>) {
        let mut to = self.append(&Packet::ClearColor { target: &target, color, rects }, words_of::<TargetRef>() + 4 + array_words(rects));
        to.put(target);
        to.put(color);
        put_array(&mut to, 0, rects);
    }

    pub(crate) fn clear_depth(&mut self, target: TargetRef, flags: u32, depth: f32, stencil: u8, rects: Option<&[Rect]>) {
        let mut to = self.append(&Packet::ClearDepth { target: &target, flags, depth, stencil, rects }, words_of::<TargetRef>() + 2 + array_words(rects));
        to.put(target);
        to.put(flags);
        to.put(depth);
        put_array(&mut to, u32::from(stencil), rects);
    }

    /// Copies the groups with the records each points to.
    ///
    /// # Safety
    /// `groups` is null or the title's array of `count` barrier groups, whose records are as many as each says.
    pub(crate) unsafe fn barrier_groups(&mut self, count: u32, groups: *const u8) {
        // SAFETY: the caller's promise.
        let groups = if count > MOST_GROUPS { None } else { unsafe { given(groups.cast::<BarrierGroup>(), count) } };
        let records: usize = groups.unwrap_or(&[]).iter().filter_map(BarrierGroup::record_words).sum();
        let own = 2 + groups.map_or(0, |groups| size_of_val(groups) / 4);
        let mut to = self.append(&Packet::BarrierGroups { count, groups }, own + 2 * records);
        let mut heads = to.split(own);
        heads.put([count, groups.map_or(NULL, |groups| groups.len() as u32)]);
        for group in groups.unwrap_or(&[]) {
            let records = match group.record_words() {
                // SAFETY: the caller's promise.
                Some(words) => to.put_all(unsafe { std::slice::from_raw_parts(group.records, words) }),
                None => std::ptr::null(),
            };
            heads.put(BarrierGroup { records, ..*group });
        }
    }
}

const COMPUTE: u32 = 1;
const NOTE: u32 = 2;
const WRITES: u32 = 4;

type Notes = [Option<TableNote>];

fn viewports<'a>(from: &mut Fields<'a>, _: &mut Notes) -> Result<Packet<'a>, Why> {
    Ok(Packet::Viewports { viewports: array(from)?.1 })
}

fn scissors<'a>(from: &mut Fields<'a>, _: &mut Notes) -> Result<Packet<'a>, Why> {
    Ok(Packet::Scissors { rects: array(from)?.1 })
}

fn heaps<'a>(from: &mut Fields<'a>, _: &mut Notes) -> Result<Packet<'a>, Why> {
    Ok(Packet::Heaps { heaps: array(from)?.1 })
}

fn barriers<'a>(from: &mut Fields<'a>, _: &mut Notes) -> Result<Packet<'a>, Why> {
    Ok(Packet::Barriers { barriers: array(from)?.1 })
}

fn table<'a>(from: &mut Fields<'a>, notes: &mut Notes) -> Result<Packet<'a>, Why> {
    let &[flags, slot] = from.one::<[u32; 2]>()?;
    let handle = *from.one()?;
    let note = if flags & NOTE != 0 {
        let &[place, _] = from.one::<[u32; 2]>()?;
        notes.get_mut(place as usize).and_then(Option::take).ok_or("the table's note is not in its place")?
    } else {
        TableNote::Nothing
    };
    let writes = if flags & WRITES != 0 { Some(*from.one()?) } else { None };
    Ok(Packet::Table { compute: flags & COMPUTE != 0, slot, handle, note, writes })
}

fn constants<'a>(from: &mut Fields<'a>, _: &mut Notes) -> Result<Packet<'a>, Why> {
    let &[slot, offset] = from.one::<[u32; 2]>()?;
    let (compute, values) = array(from)?;
    Ok(Packet::Constants { compute: compute != 0, slot, offset, values })
}

fn vertex_buffers<'a>(from: &mut Fields<'a>, _: &mut Notes) -> Result<Packet<'a>, Why> {
    match array(from)? {
        (start, Some(views)) => Ok(Packet::VertexBuffers { start, views }),
        (_, None) => Err("vertex buffers without their views"),
    }
}

fn targets<'a>(from: &mut Fields<'a>, _: &mut Notes) -> Result<Packet<'a>, Why> {
    let (depth, targets) = array(from)?;
    let depth = if depth != 0 { Some(from.one()?) } else { None };
    Ok(Packet::Targets { targets, depth })
}

fn clear_color<'a>(from: &mut Fields<'a>, _: &mut Notes) -> Result<Packet<'a>, Why> {
    Ok(Packet::ClearColor { target: from.one()?, color: *from.one()?, rects: array(from)?.1 })
}

fn clear_depth<'a>(from: &mut Fields<'a>, _: &mut Notes) -> Result<Packet<'a>, Why> {
    let (target, &flags, &depth) = (from.one()?, from.one()?, from.one()?);
    let (stencil, rects) = array(from)?;
    Ok(Packet::ClearDepth { target, flags, depth, stencil: stencil as u8, rects })
}

fn barrier_groups<'a>(from: &mut Fields<'a>, _: &mut Notes) -> Result<Packet<'a>, Why> {
    let (count, groups) = array::<BarrierGroup>(from)?;
    for group in groups.unwrap_or(&[]) {
        if let Some(words) = group.record_words()
            && from.all::<u64>(words)?.as_ptr() != group.records
        {
            return Err("a barrier group's records are not behind it");
        }
    }
    Ok(Packet::BarrierGroups { count, groups })
}
