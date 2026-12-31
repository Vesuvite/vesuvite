#[allow(unused_imports)]
use super::*;
use super::drawstat::WriteKind;

pub(super) fn raw_window(offset: u64, first: u64, count: u32, element: u32) -> Option<(u64, u32, u32)> {
    if element == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(element))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(element);
    if !start.is_multiple_of(4) || !bytes.is_multiple_of(4) {
        return None;
    }
    let shift = start % 16;
    let dwords = if bytes == 0 { 0 } else { u32::try_from((shift + bytes) / 4).ok()? };
    Some(((start - shift) / 4, dwords, shift as u32))
}

pub(super) fn typeless_as_float(format: u32) -> Option<u32> {
    Some(match format {
        1 => 2,
        5 => 6,
        15 => 16,
        39 => 41,
        _ => return None,
    })
}

/// Why the layer leaves a buffer view null without asking the backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BufferViewRefusal {
    Empty,
    PastTitleBuffer,
    PastCopy,
    RawShape,
    Stride,
    TypedFormat,
    Misaligned,
    NotWritable,
    NoCopy,
}

impl BufferViewRefusal {
    /// Whether the title can legally ask this (a tally); the rest are faults of the layer's copy or shape.
    pub(super) const fn is_legal(self) -> bool {
        matches!(self, Self::Empty | Self::PastTitleBuffer | Self::NoCopy)
    }
}

macro_rules! refused_counters {
    ($side:literal, $what:literal) => {
        [
            FaultCounter::new(FaultKind::Count, "gpu.desc", concat!($side, "_view_empty")).what(concat!($what, " is empty")),
            FaultCounter::new(FaultKind::Count, "gpu.desc", concat!($side, "_view_past_title_buffer"))
                .what(concat!($what, " lies past the title's buffer")),
            FaultCounter::new(FaultKind::Fault, "gpu.desc", concat!($side, "_view_past_copy"))
                .what(concat!($what, " lies inside the title's buffer but past the layer's copy")),
            FaultCounter::new(FaultKind::Fault, "gpu.desc", concat!($side, "_view_raw_shape"))
                .what(concat!($what, " is raw with a shape the host cannot make")),
            FaultCounter::new(FaultKind::Fault, "gpu.desc", concat!($side, "_view_stride"))
                .what(concat!($what, " is structured with a stride the host cannot make")),
            FaultCounter::new(FaultKind::Fault, "gpu.desc", concat!($side, "_view_typed_format"))
                .what(concat!($what, " is typed with a format the host cannot make")),
            FaultCounter::new(FaultKind::Fault, "gpu.desc", concat!($side, "_view_misaligned"))
                .what(concat!($what, " begins off its element grid with no buffer to show it on")),
            FaultCounter::new(FaultKind::Fault, "gpu.desc", concat!($side, "_view_not_writable"))
                .what(concat!($what, " is unordered on a host copy shaders cannot write")),
            FaultCounter::new(FaultKind::Count, "gpu.desc", concat!($side, "_view_no_copy"))
                .what(concat!($what, " is of memory with no host copy")),
        ]
    };
}

pub(crate) static SRV_REFUSED: [FaultCounter; 9] = refused_counters!("srv", "Buffer shader view");
pub(crate) static UAV_REFUSED: [FaultCounter; 9] = refused_counters!("uav", "Buffer unordered view");

pub(super) static BUFFER_VIEW_CLAMPED: FaultCounter = FaultCounter::new(FaultKind::Count, "gpu.desc", "buffer_view_clamped")
    .what("Buffer view asked more elements than the title's buffer has, made with the elements it has");

static SAID: AtomicU32 = AtomicU32::new(0);

/// What a refused view was asked, for the fault's first lines: its title buffer, its fields as the title wrote them, and its copy once found.
pub(super) struct ViewAsk<'a> {
    pub(super) address: u64,
    pub(super) title: u64,
    pub(super) view: BufferView,
    pub(super) shadow: Option<&'a crate::shadow::Shadow>,
}

fn copy_kind(shadow: &crate::shadow::Shadow) -> &'static str {
    if shadow.uploaded() {
        "object"
    } else if shadow.readback().is_some() {
        "readback"
    } else if shadow.fed() {
        "fed"
    } else if shadow.at_title_address() {
        "fixed"
    } else if shadow.owned() {
        "owned"
    } else {
        "mirrored"
    }
}

/// The copy's bytes in its own buffer: the host buffer, cut at the title memory the copy holds.
fn copy_bytes(shadow: &crate::shadow::Shadow) -> u64 {
    shadow.host_shape().0.min(shadow.span().1)
}

/// The one exit of every refused buffer view: counts it by side and reason, and says the first faults.
pub(super) fn refuse(uav: bool, why: BufferViewRefusal, ask: Option<&ViewAsk>) -> Option<MadeView> {
    let counters = if uav { &UAV_REFUSED } else { &SRV_REFUSED };
    counters[why as usize].hit();
    if !why.is_legal() && SAID.fetch_add(1, Relaxed) < 8 {
        match ask {
            Some(a) => tracing::warn!(
                uav,
                ?why,
                address = a.address,
                title = a.title,
                offset = a.shadow.map(|s| s.offset(a.address)),
                width = a.shadow.map(copy_bytes),
                format = a.view.format,
                first = a.view.first,
                count = a.view.count,
                stride = a.view.stride,
                flags = a.view.flags,
                copy = a.shadow.map_or("none", copy_kind),
                "buffer view refused, left null (said for the first 8)"
            ),
            None => tracing::warn!(uav, ?why, "buffer view refused, left null (said for the first 8)"),
        }
    }
    None
}

/// A buffer view's element fields, as the title asked them or as the host is given them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BufferView {
    pub(super) format: u32,
    pub(super) first: u64,
    pub(super) count: u32,
    pub(super) stride: u32,
    pub(super) flags: u32,
}

impl BufferView {
    fn raw(&self) -> bool {
        (self.flags & 1) != 0
    }
}

/// A shader view's fields as the host is asked them: a typed view of a typeless format reads it as float.
pub(super) fn shader_view(words: &[u32; 10]) -> BufferView {
    let (format, first, count, stride, flags) = srv_buffer_fields(words);
    let mut asked = BufferView { format, first, count, stride, flags };
    if stride == 0 && !asked.raw() && let Some(float) = typeless_as_float(format) {
        asked.format = float;
    }
    asked
}

/// An unordered view's fields as the title asked them.
pub(super) fn unordered_view(words: &[u32; 10]) -> BufferView {
    let (format, first, count, stride, _, flags) = uav_buffer_fields(words);
    BufferView { format, first, count, stride, flags }
}

/// A view's whole elements inside the title's buffer, made only by [`title_view_range`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TitleRange {
    first: u64,
    count: u32,
    element: u64,
    clamped: bool,
}

impl TitleRange {
    /// The range's byte offset and length from the buffer's start; both end inside the buffer, so neither overflows.
    pub(super) fn bytes(&self) -> (u64, u64) {
        (self.first * self.element, u64::from(self.count) * self.element)
    }
}

/// The one judgement of `asked` against the title's buffer of `title` bytes, shared by preparation and making: its shape, then its elements cut at the buffer's end. Counts nothing.
pub(super) fn title_view_range(asked: BufferView, title: u64) -> Result<TitleRange, BufferViewRefusal> {
    let element = view_element(asked.format, asked.stride, asked.raw())?;
    if asked.count == 0 {
        return Err(BufferViewRefusal::Empty);
    }
    let room = (title / element).saturating_sub(asked.first);
    if room == 0 {
        return Err(BufferViewRefusal::PastTitleBuffer);
    }
    let count = u32::try_from(room).map_or(asked.count, |room| asked.count.min(room));
    Ok(TitleRange { first: asked.first, count, element, clamped: count < asked.count })
}

/// The bytes of one element of a view of this shape, or why the host cannot make it.
pub(super) fn view_element(format: u32, stride: u32, raw: bool) -> Result<u64, BufferViewRefusal> {
    use crate::resource::family;
    if raw {
        return if format == 39 && stride == 0 { Ok(4) } else { Err(BufferViewRefusal::RawShape) };
    }
    if stride > 0 {
        return if format == 0 && stride <= 2048 && stride.is_multiple_of(4) {
            Ok(u64::from(stride))
        } else {
            Err(BufferViewRefusal::Stride)
        };
    }
    let typeless = family(format) == format && format.checked_add(1).is_some_and(|next| family(next) == format);
    match crate::resource::element(format) {
        Some((bytes, 1)) if format != 0 && !typeless && bytes > 0 => Ok(bytes),
        _ => Err(BufferViewRefusal::TypedFormat),
    }
}

/// Whether `count` elements of `element` bytes from `first` end inside `width` bytes.
fn inside(first: u64, count: u32, element: u64, width: u64) -> Result<(), BufferViewRefusal> {
    match first.checked_add(u64::from(count)).and_then(|end| end.checked_mul(element)) {
        Some(end) if end <= width => Ok(()),
        _ => Err(BufferViewRefusal::PastCopy),
    }
}

/// The host view of `asked` in its title `range`, and its byte shift, or why none: lowered at `offset` and judged against `copy` (the copy's bytes in its buffer) or `grid`'s (offset, copy bytes) in a buffer on the element grid.
pub(super) fn host_view(
    asked: BufferView,
    range: TitleRange,
    offset: u64,
    copy: u64,
    grid: impl FnOnce(u64) -> Option<(u64, u64)>,
) -> Result<(BufferView, u32), BufferViewRefusal> {
    if range.clamped {
        BUFFER_VIEW_CLAMPED.hit();
    }
    fit_view(asked, range, offset, copy, grid)
}

/// [`host_view`], counting nothing.
fn fit_view(
    asked: BufferView,
    range: TitleRange,
    offset: u64,
    copy: u64,
    grid: impl FnOnce(u64) -> Option<(u64, u64)>,
) -> Result<(BufferView, u32), BufferViewRefusal> {
    let TitleRange { count, element, .. } = range;
    let untyped = if asked.raw() { 4 } else { asked.stride };
    if let Some((first, dwords, shift)) = raw_window(offset, asked.first, count, untyped) {
        inside(first, dwords, 4, copy)?;
        return Ok((BufferView { format: 39, first, count: dwords, stride: 0, flags: 1 }, shift));
    }
    let (start, width) = if offset.is_multiple_of(element) {
        (offset, copy)
    } else {
        grid(element).ok_or(BufferViewRefusal::Misaligned)?
    };
    let first = asked.first.checked_add(start / element).ok_or(BufferViewRefusal::PastCopy)?;
    if asked.raw() && !first.is_multiple_of(4) {
        return Err(BufferViewRefusal::RawShape);
    }
    inside(first, count, element, width)?;
    Ok((BufferView { first, count, ..asked }, ((first * element) % 16) as u32))
}

/// A buffer view judged inside its title buffer by [`titled`]: the only way to its copy and host view, so no refusal of the title's own range is ever one of the copy's.
pub(super) struct Titled {
    uav: bool,
    address: u64,
    title: u64,
    said: BufferView,
    asked: BufferView,
    range: TitleRange,
}

/// The view `words` asks of the title's buffer of `title` bytes at `address`, or `None` once refused by side and reason; a range ending past `u64` lies past that buffer.
pub(super) fn titled(uav: bool, address: u64, title: u64, words: &[u32; 10]) -> Option<Titled> {
    match judged(uav, address, title, words) {
        Ok(titled) => Some(titled),
        Err((why, view)) => {
            refuse(uav, why, Some(&ViewAsk { address, title, view, shadow: None }));
            None
        }
    }
}

/// [`titled`], counting nothing: else why, and the view as asked.
pub(super) fn judged(uav: bool, address: u64, title: u64, words: &[u32; 10]) -> Result<Titled, (BufferViewRefusal, BufferView)> {
    let asked = if uav { unordered_view(words) } else { shader_view(words) };
    let said = if uav { asked } else { BufferView { format: srv_buffer_fields(words).0, ..asked } };
    let range = title_view_range(asked, title).and_then(|range| {
        let (offset, len) = range.bytes();
        let end = address.checked_add(offset).and_then(|at| at.checked_add(len));
        end.map(|_| range).ok_or(BufferViewRefusal::PastTitleBuffer)
    });
    match range {
        Ok(range) => Ok(Titled { uav, address, title, said, asked, range }),
        Err(why) => Err((why, said)),
    }
}

impl Titled {
    fn refuse(&self, why: BufferViewRefusal, shadow: Option<&crate::shadow::Shadow>) -> Option<MadeView> {
        refuse(self.uav, why, Some(&ViewAsk { address: self.address, title: self.title, view: self.said, shadow }))
    }

    /// Refuses the view as of memory with no host copy.
    pub(super) fn no_copy(&self) -> Option<MadeView> {
        self.refuse(BufferViewRefusal::NoCopy, None)
    }

    /// The view made on the copy of its title buffer, looked up now, with `stride` its slot's stride word.
    fn make_meta(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        stride: u32,
    ) -> Option<MadeView> {
        let Some(shadow) = crate::shadow::found(self.address, self.title) else {
            return self.no_copy();
        };
        self.make_on_meta(&shadow, heap, slot, stride)
    }

    /// The view made on `shadow`, a copy holding its title buffer and maybe more, written with its `[shift, stride]` words in one backend write.
    pub(super) fn make_on_meta(
        &self,
        shadow: &Arc<crate::shadow::Shadow>,
        heap: DescHeapHandle,
        slot: u32,
        stride: u32,
    ) -> Option<MadeView> {
        if self.uav {
            buffer_uav_on(shadow, self, heap, slot, stride)
        } else {
            buffer_srv_on(shadow, self, heap, slot, stride)
        }
    }

    #[cfg(test)]
    pub(super) fn make_on(
        &self,
        shadow: &Arc<crate::shadow::Shadow>,
        heap: DescHeapHandle,
        slot: u32,
    ) -> Option<(Kept, u32)> {
        self.make_on_meta(shadow, heap, slot, 0).map(|made| (made.kept, made.meta.legacy_shift()))
    }
}

/// A title buffer view of `title` bytes at `address`, judged against that buffer before its copy is looked up; `view` gives its side, words and slot stride.
pub(super) fn buffer_view_meta(
    view: &View,
    address: u64,
    title: u64,
    heap: DescHeapHandle,
    slot: u32,
) -> Option<MadeView> {
    let (uav, words) = buffer_words(view)?;
    titled(uav, address, title, &words)?.make_meta(heap, slot, view_stride(view).unwrap_or(0))
}

#[cfg(test)]
pub(super) fn buffer_view(
    uav: bool,
    address: u64,
    title: u64,
    words: &[u32; 10],
    heap: DescHeapHandle,
    slot: u32,
) -> Option<(Kept, u32)> {
    titled(uav, address, title, words)?.make_meta(heap, slot, 0).map(|made| (made.kept, made.meta.legacy_shift()))
}

/// A buffer view's side (unordered or not) and the title's ten view words; `None` for any other view.
pub(super) fn buffer_words(view: &View) -> Option<(bool, [u32; 10])> {
    match view {
        View::Shader(_, Some(words)) => Some((false, *words)),
        View::Unordered(_, _, Some(words)) => Some((true, *words)),
        View::Placed(unordered, resource, desc) if resource[0] == 1 => Some((*unordered, desc[..10].try_into().ok()?)),
        _ => None,
    }
}

fn buffer_srv_on(
    shadow: &Arc<crate::shadow::Shadow>,
    view: &Titled,
    heap: DescHeapHandle,
    slot: u32,
    stride: u32,
) -> Option<MadeView> {
    let address = view.address;
    let mut on_grid: Option<BufferId> = None;
    let grid = |element| {
        let (buffer, at, bytes) = shadow.on_element(address, element)?;
        on_grid = Some(buffer);
        Some((at, bytes.min(at.saturating_add(shadow.left(address)))))
    };
    let (made, shift) = match host_view(view.asked, view.range, shadow.offset(address), copy_bytes(shadow), grid) {
        Ok(made) => made,
        Err(why) => return view.refuse(why, Some(shadow)),
    };
    let buf = on_grid.unwrap_or(shadow.buffer);
    let desc = BufferSrvDesc {
        format: DxgiFormat(made.format),
        first_element: made.first,
        num_elements: made.count,
        structure_byte_stride: made.stride,
        flags: made.flags,
        byte_offset: 0,
    };
    let meta = SlotMeta::Buffer { shift, stride, atomic: true };
    let status = view_backend()?.write_srv_buffer_with_meta(heap, slot, buf, &desc, meta.words());
    if !view_write_accepted(WriteKind::SrvBuffer, status) {
        return None;
    }
    Some(MadeView { kept: Some(KeptResource::Buffer(KeptBuffer::new(buf))), meta })
}

/// [`buffer_srv_on`]'s unordered view: never off the element grid, on a copy shaders can write.
fn buffer_uav_on(
    shadow: &Arc<crate::shadow::Shadow>,
    view: &Titled,
    heap: DescHeapHandle,
    slot: u32,
    stride: u32,
) -> Option<MadeView> {
    if shadow.host_shape().1 & 0x4 == 0 {
        return view.refuse(BufferViewRefusal::NotWritable, Some(shadow));
    }
    let (made, shift) = match host_view(view.asked, view.range, shadow.offset(view.address), copy_bytes(shadow), |_| None) {
        Ok(made) => made,
        Err(why) => return view.refuse(why, Some(shadow)),
    };
    let desc = BufferUavDesc {
        format: DxgiFormat(made.format),
        first_element: made.first,
        num_elements: made.count,
        structure_byte_stride: made.stride,
        counter_offset_in_bytes: 0,
        flags: made.flags,
        counter_buffer: None,
    };
    let buf = shadow.buffer;
    let meta = SlotMeta::Buffer { shift, stride, atomic: true };
    let status = view_backend()?.write_uav_buffer_with_meta(heap, slot, buf, &desc, meta.words());
    if !view_write_accepted(WriteKind::UavBuffer, status) {
        return None;
    }
    Some(MadeView { kept: Some(KeptResource::Buffer(KeptBuffer::new(buf))), meta })
}

/// Bytes of the host view of a constant view of `size`: no more, since the console reads zero past its end; whole `vec4`s, since shaders fetch those.
pub(crate) fn constant_bytes(size: u32) -> u32 {
    const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(16)
}

static CONSTANT_COPIED: vesuvite_core::faults::FaultCounter =
    vesuvite_core::faults::FaultCounter::new(vesuvite_core::faults::FaultKind::Count, "gpu.desc", "constant_view_copied")
        .what("constant buffer views that start or end inside 16 bytes, or have no host copy, so their bytes were copied into an aligned, zero-filled buffer");
static CONSTANT_NULL: vesuvite_core::faults::FaultCounter =
    vesuvite_core::faults::FaultCounter::new(vesuvite_core::faults::FaultKind::Fault, "gpu.desc", "constant_view_null")
        .what("constant buffer views that must be copied and were not, so that shaders read zeros");

/// Copies the first `into.len()` bytes of the constant view `(address, size)` from title memory. Whether it could; counted either way, for else the view is null.
pub(crate) fn copy_constants(address: u64, size: u32, into: &mut [u8]) -> bool {
    if !crate::host::read_into(address as *const u8, into) {
        constant_null(address, size, if crate::pieces::holds(address, 1) { "its bytes are on the card only, in a piece" } else { "its memory cannot be read" });
        return false;
    }
    let count = CONSTANT_COPIED.hit();
    if vesuvite_core::faults::should_warn_pow2(count) {
        tracing::warn!(count, address, size, "descriptor: a constant view off 16 bytes, or with no host copy, was copied");
    }
    true
}

fn constant_null(address: u64, size: u32, why: &'static str) {
    let count = CONSTANT_NULL.hit();
    if vesuvite_core::faults::should_warn_pow2(count) {
        tracing::error!(count, address = format_args!("{address:#x}"), size, why, "descriptor: a constant view is null, shaders read zeros (counted; said at each count that doubles)");
    }
}

/// The constant views copied and those null since the start.
#[cfg(test)]
pub(crate) fn constant_counts() -> [u64; 2] {
    [CONSTANT_COPIED.get(), CONSTANT_NULL.get()]
}

/// The GPU address of a constant view that may name `shadow` itself, since it shows whole `vec4`s; `None` when its bytes must be copied ([`copy_constants`]).
pub(crate) fn constant_place(shadow: &crate::shadow::Shadow, address: u64, size: u32) -> Option<u64> {
    let gpu = shadow.gpu(address);
    let left = shadow.host_shape().0.saturating_sub(shadow.offset(address));
    whole_vec4s(gpu, left, size).then_some(gpu)
}

pub(super) fn whole_vec4s(gpu: u64, left: u64, size: u32) -> bool {
    gpu.is_multiple_of(16) && size.is_multiple_of(16) && u64::from(constant_bytes(size)).min(left).is_multiple_of(16)
}

#[cfg(test)]
#[test]
fn a_constant_view_names_its_copy_only_on_whole_vec4s() {
    assert!(whole_vec4s(0x1010, 4096, 256));
    assert!(whole_vec4s(0x1010, 48, 256), "the buffer ends on a vec4 of the view");
    for (gpu, left) in [(0x1008, 4096), (0x1004, 4096), (0x1010, 100), (0x1010, 6)] {
        assert!(!whole_vec4s(gpu, left, 256), "gpu {gpu:#x} left {left}");
    }
    assert!(whole_vec4s(0x1010, 4096, 80));
    assert!(!whole_vec4s(0x1010, 4096, 84), "the neighbour's bytes would fill its last vec4");
}

#[cfg(test)]
#[test]
fn a_constant_view_shows_no_byte_past_its_size() {
    for size in [16, 32, 48, 64, 80, 240, 256, 32_304, 65_536] {
        assert_eq!(constant_bytes(size), size);
    }
    assert_eq!(constant_bytes(1 << 20), 65_536);
}

/// The bytes of a constant view of `size` that the title put there.
pub(crate) fn constants_read(size: u32) -> usize {
    size.min(constant_bytes(size)) as usize
}

pub(super) fn fits(image: ImageId, format: &mut DxgiFormat, unordered: bool, casts: &[u32]) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    let Some(b) = view_backend() else {
        return false;
    };
    let d = b.image_desc(image);
    let allowed = if unordered { d.flags & 0x4 != 0 } else { d.flags & 0x8 == 0 };
    let own = d.format.0;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        return false;
    }
    let typeless = family(own) == own && family(own + 1) == own;
    if unordered
        && let Some(&(_, linear)) = crate::resource::SRGB.iter().find(|&&(s, _)| s == format.0)
    {
        format.0 = linear;
    }
    let view = format.0;
    if view == 0 {
        return !typeless;
    }
    if view != own && casts.contains(&view) {
        return true;
    }
    if view != own && crate::resource::target_format(view) == own {
        *format = d.format;
        return true;
    }
    if family(view) != family(own) {
        return false;
    }
    true
}

pub(super) fn in_texture_srv(image: ImageId, desc: &ImageSrvDesc) -> bool {
    let Some(b) = view_backend() else {
        return false;
    };
    let d = b.image_desc(image);
    let mips = u32::from(d.mip_levels).max(1);
    let depth = u32::from(d.depth_or_array_size).max(1);
    let within = |first: u32, count: u32, of: u32| first < of && (count == u32::MAX || (count > 0 && count <= of - first));
    match desc.dimension {
        2 | 4 | 8 | 9 => within(desc.most_detailed_mip, desc.mip_levels, mips),
        3 | 5 => {
            within(desc.most_detailed_mip, desc.mip_levels, mips)
                && within(desc.first_array_slice, desc.array_size, depth)
        }
        _ => true,
    }
}

pub(super) fn in_texture_uav(image: ImageId, desc: &ImageUavDesc) -> bool {
    let Some(b) = view_backend() else {
        return false;
    };
    let d = b.image_desc(image);
    let mips = u32::from(d.mip_levels).max(1);
    let depth = u32::from(d.depth_or_array_size).max(1);
    let within = |first: u32, count: u32, of: u32| first < of && (count == u32::MAX || (count > 0 && count <= of - first));
    match desc.dimension {
        2 | 4 => desc.mip_slice < mips,
        3 | 5 => desc.mip_slice < mips && within(desc.first_array_slice, desc.array_size, depth),
        8 => desc.mip_slice < mips && within(desc.first_array_slice, desc.array_size, (depth >> desc.mip_slice.min(31)).max(1)),
        _ => true,
    }
}

pub(super) fn twin_uav(twin: ImageId, words: Option<&[u32; 10]>) -> Option<ImageUavDesc> {
    let d = view_backend()?.image_desc(twin);
    let mut desc = image_uav_desc(twin, words);
    if d.format.0 == 60 {
        desc.plane_slice = 0;
        if !crate::resource::stencil_home::uav_names_stencil(words) {
            return None;
        }
        desc.format = DxgiFormat(62);
        return Some(desc);
    }
    desc.format.0 = match (desc.format.0, d.format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}
