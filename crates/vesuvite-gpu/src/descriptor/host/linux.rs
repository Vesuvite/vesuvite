use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use vesuvite_gpu_abi::{
    BufferId, BufferSrvDesc, BufferUavDesc, CbvDesc, ComponentMapping, DescHeapHandle, DescHeapKind, DxgiFormat, ImageId,
    ImageSrvDesc, ImageUavDesc, MemoryPool, SamplerDesc,
};

use vesuvite_core::faults::{FaultCounter, FaultKind};

use crate::descriptor::View;

const PORTABLE_VIEWS: u32 = vesuvite_gpu_abi::MAX_VIEW_SLOTS_PORTABLE;
const SINGLES: u32 = 1 << 17;
const STAGED: u32 = 1 << 18;

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct KeptBuffer(BufferId);

impl KeptBuffer {
    pub(crate) fn new(id: BufferId) -> Self {
        crate::host::ref_buffer(id);
        Self(id)
    }
}

impl Clone for KeptBuffer {
    fn clone(&self) -> Self {
        Self::new(self.0)
    }
}

impl Drop for KeptBuffer {
    fn drop(&mut self) {
        crate::host::unref_buffer(self.0);
    }
}

/// What a slot shows, held as long as the slot shows it.
#[derive(Clone)]
pub(crate) enum KeptResource {
    Buffer(KeptBuffer),
    Owned(crate::host::OwnedBuffer),
    Texture(Arc<crate::resource::HostTexture>, Option<crate::resource::PlacedRef>),
    Event(ImageId, Arc<crate::texevents::Hosted>),
}

impl KeptResource {
    /// The host image it shows, if it is a texture.
    pub(crate) fn image(&self) -> Option<ImageId> {
        match self {
            Self::Texture(texture, _) => Some(texture.image),
            Self::Event(image, _) => Some(*image),
            Self::Buffer(_) | Self::Owned(_) => None,
        }
    }
}

impl PartialEq for KeptResource {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Buffer(a), Self::Buffer(b)) => a == b,
            (Self::Owned(a), Self::Owned(b)) => a.id() == b.id(),
            (Self::Texture(a, ga), Self::Texture(b, gb)) => {
                Arc::ptr_eq(a, b)
                    && match (ga, gb) {
                        (Some(x), Some(y)) => Arc::ptr_eq(x.as_arc(), y.as_arc()),
                        (None, None) => true,
                        _ => false,
                    }
            }
            (Self::Event(a, x), Self::Event(b, y)) => a == b && Arc::ptr_eq(x, y),
            _ => false,
        }
    }
}

impl Eq for KeptResource {}

pub(in crate::descriptor) type Kept = Option<KeptResource>;

/// Counts only a host backend's `ViewWrite::Failed`; the layer's own refusals count in `SRV_REFUSED` / `UAV_REFUSED`.
pub(crate) static REFUSED_VIEWS: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.desc", "refused_views").what("Descriptor view write failed in the host backend (ViewWrite::Failed)");

fn region_sizes(size: u32) -> (u32, u32) {
    if size >= 1_000_000 {
        (SINGLES, STAGED)
    } else {
        let singles = (size / 4).clamp(16_384, SINGLES);
        let staged = (size / 16).min(4_096);
        (singles, staged)
    }
}

fn title_end(size: u32) -> u32 {
    let (singles, staged) = region_sizes(size);
    size.saturating_sub(2 + singles + staged)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::descriptor) struct ViewGeometry {
    pub(in crate::descriptor) views: u32,
    pub(in crate::descriptor) title_null: u32,
    pub(in crate::descriptor) heap_limit: u32,
    pub(in crate::descriptor) dynamic_base: u32,
    pub(in crate::descriptor) singles: u32,
    pub(in crate::descriptor) staged: u32,
}

impl ViewGeometry {
    pub(in crate::descriptor) fn of(views: u32) -> Self {
        let (singles, staged) = region_sizes(views);
        let title_null = title_end(views);
        Self {
            views,
            title_null,
            heap_limit: views.saturating_sub(1),
            dynamic_base: title_null + 1,
            singles,
            staged,
        }
    }
}

/// How the old view heaps are divided; asked of the device once. Nothing but [`HostHeap`] goes by it.
fn view_geometry() -> ViewGeometry {
    static OF_RUN: std::sync::OnceLock<ViewGeometry> = std::sync::OnceLock::new();
    *OF_RUN.get_or_init(|| {
        let views = crate::backend::backend()
            .map(|b| {
                let cap = b.capabilities().view_heap_limit;
                let req = if cap > 32_768 { cap } else { PORTABLE_VIEWS };
                match b.create_descriptor_heap(DescHeapKind::View, req) {
                    Ok((handle, info)) => {
                        b.destroy_descriptor_heap(handle);
                        info.count
                    }
                    Err(_) => req.min(PORTABLE_VIEWS),
                }
            })
            .filter(|&v| v > 32_768)
            .unwrap_or(PORTABLE_VIEWS);
        let g = ViewGeometry::of(views);
        tracing::info!(
            views = g.views,
            title_slots = g.title_null,
            singles = g.singles,
            staged = g.staged,
            "host view heaps: limit configured from HostBackend"
        );
        g
    })
}

pub(crate) mod buffer_null {
    pub(crate) const NO_COPY: u8 = 10;
    pub(crate) const OFF_ELEMENT: u8 = 11;
    pub(crate) const OFF_ELEMENT_NO_ALIAS: u8 = 12;
    pub(crate) const TYPELESS: u8 = 13;
    pub(crate) const NO_ELEMENTS: u8 = 14;
    pub(crate) const PAST_END: u8 = 15;
    pub(crate) const RAW_REFUSED: u8 = 16;
    pub(crate) const REFUSED: u8 = 17;
    pub(crate) const NOT_WRITABLE: u8 = 18;
    pub(crate) const STRUCTURED_OFF_16: u8 = 19;
    pub(crate) const ROOT_OFF_16: u8 = 20;
}

fn srv_buffer_fields(words: &[u32; 10]) -> (u32, u64, u32, u32, u32) {
    let format = crate::resource::pc_format(words[0]);
    let first = u64::from(words[4]) | (u64::from(words[5]) << 32);
    (format, first, words[6], words[7], words[8])
}

fn uav_buffer_fields(words: &[u32; 10]) -> (u32, u64, u32, u32, u64, u32) {
    let format = crate::resource::pc_format(words[0]);
    let first = u64::from(words[2]) | (u64::from(words[3]) << 32);
    let counter = u64::from(words[6]) | (u64::from(words[7]) << 32);
    (format, first, words[4], words[5], counter, words[8])
}

pub(in crate::descriptor) fn view_stride(view: &View) -> Option<u32> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    let (format, stride, raw) = if unordered {
        let (f, _, _, s, _, flags) = uav_buffer_fields(words);
        (f, s, (flags & 1) != 0)
    } else {
        let (f, _, _, s, flags) = srv_buffer_fields(words);
        (f, s, (flags & 1) != 0)
    };
    Some(if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32)
    })
}

#[derive(Clone)]
pub(crate) struct PlacedView {
    view: View,
    guard: Option<crate::resource::PlacedRef>,
}

impl PlacedView {
    #[cfg(test)]
    pub(in crate::descriptor) fn new(view: View, guard: Option<crate::resource::PlacedRef>) -> Self {
        Self { view, guard }
    }

    pub(crate) fn view(&self) -> &View {
        &self.view
    }

    pub(crate) fn guard(&self) -> Option<&crate::resource::PlacedRef> {
        self.guard.as_ref()
    }
}

#[derive(Clone)]
pub(crate) struct TextureUse {
    pub(crate) placed: Option<PlacedView>,
    pub(crate) side: TextureSide,
}

#[derive(Clone, Default)]
pub(crate) struct TextureSide {
    pub(crate) cast: bool,
    pub(crate) image: Option<ImageId>,
    pub(crate) copy: Option<Arc<crate::resource::HostTexture>>,
    pub(crate) twin: Option<Arc<crate::resource::Twin>>,
    /// For a shader view: it shows `twin`, where the stencil it names lives, and not `copy`.
    pub(crate) shows_twin: bool,
    pub(crate) alias: Option<usize>,
}

impl TextureSide {
    /// The host image the view shows.
    pub(crate) fn shown(&self) -> Option<&Arc<crate::resource::HostTexture>> {
        match &self.twin {
            Some(twin) if self.shows_twin => Some(&twin.colour),
            _ => self.copy.as_ref(),
        }
    }

    /// The words of a shader view on the image it shows ([`Self::shown`]).
    pub(crate) fn words_on_shown(&self, words: Option<&[u32; 10]>) -> Option<[u32; 10]> {
        let words = words.copied();
        if self.shows_twin { words.as_ref().map(crate::resource::stencil_home::stencil_srv_on_twin) } else { words }
    }

    /// Which image of a title texture's host side a shader view `words` of it shows. Makes nothing.
    pub(crate) fn shader((copy, twin): crate::resource::Made, words: Option<&[u32; 10]>) -> Self {
        let twin = twin.filter(|t| t.stencil.tracked() && crate::resource::stencil_home::srv_names_stencil(words));
        let shows_twin = twin.as_ref().is_some_and(|t| t.stencil.shows_twin());
        let image = match &twin {
            Some(t) if shows_twin => t.colour.image,
            _ => copy.image,
        };
        TextureSide { image: Some(image), copy: Some(copy), shows_twin, twin, ..TextureSide::default() }
    }

    pub(crate) fn of(view: &View, placed: bool) -> Self {
        match view {
            View::Shader(r, words) => {
                let this = *r as crate::object::This;
                let side = crate::resource::host_side(this).map(|made| Self::shader(made, words.as_ref()));
                TextureSide {
                    cast: placed && !crate::resource::made_for_views(this),
                    alias: crate::resource::alias_of(this).map(|source| source as usize),
                    ..side.unwrap_or_default()
                }
            }
            View::Unordered(r, _, _) => match crate::resource::host_side(*r as crate::object::This) {
                Some((copy, twin)) => TextureSide {
                    image: Some(copy.image),
                    copy: Some(copy),
                    twin,
                    ..TextureSide::default()
                },
                None => TextureSide::default(),
            },
            _ => TextureSide::default(),
        }
    }
}

pub(crate) fn texture_use(view: &View) -> Option<TextureUse> {
    texture_use_with_placed(view, placed_texture(view))
}

pub(crate) fn texture_use_with_placed(view: &View, placed: Option<PlacedView>) -> Option<TextureUse> {
    const BUFFER: u32 = 1;
    let shown = placed.as_ref().map_or(view, PlacedView::view);
    let texture = match shown {
        View::Shader(r, _) | View::Unordered(r, ..) => {
            *r != 0 && crate::resource::buffer_bytes(*r as crate::object::This).is_none()
        }
        View::Placed(false, resource, _) => resource[0] != BUFFER,
        _ => false,
    };
    if !texture {
        return None;
    }
    let side = TextureSide::of(shown, placed.is_some());
    Some(TextureUse { placed, side })
}

pub(crate) fn placed_texture(view: &View) -> Option<PlacedView> {
    placed_texture_with(view, false)
}

/// The title address a placed view's description names.
pub(crate) fn placed_address(desc: &[u32; 16]) -> u64 {
    u64::from(desc[10]) | (u64::from(desc[11]) << 32)
}

/// What a placed view of a texture is a view of, as its address stands at the moment; a title object as `T`.
pub(crate) enum PlacedNames<T> {
    /// A texture of the title's events (`crate::texevents`).
    Event,
    /// The title's texture the host writes there.
    Target(T),
    /// The title's texture the host writes there, seen in this other format, if its host copy turns out castable to it; else as [`Self::Own`].
    Cast(T, u32),
    /// The texture made for views of this description placed there, and why it is not the one the host writes, if there is one.
    Own(Option<crate::resource::Left>),
}

/// What `view` names, a title object as `take` takes it under its table's lock. `None`: no placed view of a texture. Reads the tables of what lies at its address and makes nothing; today's path and `crate::descriptor::cardrec::now` both choose here.
pub(crate) fn placed_names<T>(view: &View, take: impl FnOnce(crate::object::This) -> T) -> Option<PlacedNames<T>> {
    const BUFFER: u32 = 1;
    let View::Placed(unordered, resource, desc) = view else { return None };
    if resource[0] == BUFFER {
        return None;
    }
    if crate::texevents::takes(view) {
        return Some(PlacedNames::Event);
    }
    let address = placed_address(desc);
    if *unordered {
        return Some(crate::resource::target_named(address, take).map_or(PlacedNames::Own(None), PlacedNames::Target));
    }
    let format = if desc[0] != 0 { desc[0] } else { resource[8] };
    Some(match crate::resource::cast_named(address, resource, format, take) {
        Some(Ok(written)) => PlacedNames::Cast(written, format),
        Some(Err(why)) => PlacedNames::Own(Some(why)),
        None => PlacedNames::Own(None),
    })
}

/// The view of a title texture, or of one of ours at its address, that the placed `view` stands for: chosen ([`placed_names`]), and what the choice needs made now.
pub(crate) fn placed_texture_with(view: &View, making: bool) -> Option<PlacedView> {
    use crate::formatviews::{N, add};
    let View::Placed(unordered, resource, desc) = view else { return None };
    let words: Option<[u32; 10]> = desc.first_chunk().copied();
    let of = |this: crate::object::This, guard| {
        let r = this as usize;
        PlacedView { view: if *unordered { View::Unordered(r, 0, words) } else { View::Shader(r, words) }, guard }
    };
    let left = match placed_names(view, |this| this)? {
        PlacedNames::Event => return None,
        PlacedNames::Target(texture) => return Some(of(texture, None)),
        PlacedNames::Cast(written, format) => match crate::resource::cast_made(written, format) {
            Ok(copy) => {
                if making {
                    add(N::Views, 1);
                    copy.note_cast_view();
                }
                return Some(of(written, None));
            }
            Err(why) => Some(why),
        },
        PlacedNames::Own(left) => left,
    };
    if making && let Some(why) = left {
        add(
            match why {
                crate::resource::Left::Shape => N::LeftShape,
                crate::resource::Left::NotCastable => N::LeftNotCastable,
            },
            1,
        );
    }
    let guard = crate::resource::texture_at(placed_address(desc), resource)?;
    Some(of(guard.this(), Some(guard)))
}

/// A placed buffer view's title buffer: its address and the resource's width.
fn placed_buffer(resource: &[u32; 14], desc: &[u32; 16]) -> (u64, u64) {
    let base = placed_address(desc);
    (base, u64::from(resource[4]) | (u64::from(resource[5]) << 32))
}

/// The title bytes a buffer view shows, judged and clamped by [`title_view_range`] exactly as its making is; `None` for a view made null.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, title, words, unordered): (u64, u64, &[u32; 10], bool) = match view {
        View::Shader(r, Some(desc)) | View::Unordered(r, _, Some(desc)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            (data as u64, len, desc, matches!(view, View::Unordered(..)))
        }
        View::Placed(unordered, resource, desc) if resource[0] == 1 => {
            let (base, width) = placed_buffer(resource, desc);
            (base, width, desc[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    let asked = if unordered { unordered_view(words) } else { shader_view(words) };
    let (offset, len) = title_view_range(asked, title).ok()?.bytes();
    let at = base.checked_add(offset)?;
    at.checked_add(len)?;
    Some((at, len))
}

/// Whether the record at `handle` names a buffer view that shows bytes: any other reads as zeros in a null slot too.
pub(crate) fn names_buffer_bytes(handle: u64) -> bool {
    crate::descriptor::view(handle).as_ref().and_then(buffer_range).is_some_and(|(_, len)| len > 0)
}

pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        View::Placed(_, resource, desc) if resource[0] == 1 => {
            let (base, width) = placed_buffer(resource, desc);
            let read_end = buffer_range(view).map_or(base.saturating_add(width), |(at, len)| at.saturating_add(len));
            Some((base, crate::shadow::view_extent(base, width, read_end)))
        }
        _ => None,
    }
}

pub(crate) fn buffer_copy(view: &View) -> Option<(crate::shadow::Found, u64, u64)> {
    buffer_copy_by(view).map(|(copy, _)| copy)
}

pub(crate) fn buffer_copy_by(view: &View) -> Option<((crate::shadow::Found, u64, u64), (u64, u64))> {
    buffer_copy_watched(view)?.0
}

#[allow(clippy::type_complexity)]
pub(crate) fn buffer_copy_watched(
    view: &View,
) -> Option<(Option<((crate::shadow::Found, u64, u64), (u64, u64))>, (u64, u64))> {
    let (address, len) = buffer_range(view)?;
    if len == 0 {
        return None;
    }
    let extent = buffer_extent(view);
    let end = address.saturating_add(len);
    let watch = extent.map_or((address, end), |(base, width)| {
        (base.min(address), base.saturating_add(width.max(1)).max(end))
    });
    if let Some((base, width)) = extent
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = crate::shadow::found(base, width)
    {
        return Some((Some(((shadow, address, len), (base, width))), watch));
    }
    let found = crate::shadow::found(address, len).map(|shadow| ((shadow, address, len), (address, len)));
    Some((found, watch))
}

pub(crate) fn view_words<T>(desc: &T) -> [u32; 10] {
    let mut out = [0u32; 10];
    let bytes = size_of::<T>().min(size_of::<[u32; 10]>());
    unsafe { std::ptr::copy_nonoverlapping(std::ptr::from_ref(desc).cast::<u8>(), out.as_mut_ptr().cast::<u8>(), bytes) };
    out
}

pub(crate) mod drawstat;

mod buffer_views;
#[allow(unused_imports)]
pub use buffer_views::*;

mod make_view;
#[allow(unused_imports)]
pub use make_view::*;

mod asked_of_set;
pub(in crate::descriptor) use asked_of_set::{read_in_set, typed_in_set, written_in_set};

#[cfg(test)]
mod mock_backend;
#[cfg(test)]
mod buffer_views_tests;
#[cfg(test)]
mod make_view_tests;

#[cfg(test)]
mod image_fit_tests;

#[cfg(test)]
mod placed_ref_tests;
