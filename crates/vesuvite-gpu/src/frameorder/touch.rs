//! The memory a step may read or write, by the title's own addresses: two resources over the same memory show the same bytes.

use std::sync::Mutex;

use vesuvite_gpu_abi::{CopyEnd, DxgiFormat, ImageId};

use crate::descriptor::View;
use crate::object::This;

/// Every subresource.
const ALL: u32 = u32::MAX;

/// Which subresources of an image: first and count of its mips, slices and planes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Images {
    pub(crate) mips: (u32, u32),
    pub(crate) slices: (u32, u32),
    pub(crate) planes: (u32, u32),
}

impl Images {
    pub(crate) const WHOLE: Self = Self { mips: (0, ALL), slices: (0, ALL), planes: (0, ALL) };
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Place {
    Buffer { at: u64, len: u64 },
    /// `shape`: dimension, width, height, depth or slices, mips, format.
    Image { at: u64, len: u64, shape: [u32; 6], part: Images },
    /// A ray tracing structure, by the title's address of it.
    Structure { at: u64 },
    /// Memory of the layer's own, which is no copy of the title's: the host's handle and the bytes.
    Host { handle: u64, at: u64, len: u64 },
}

/// How the step names the memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Via {
    Constants,
    Read,
    Unordered,
    Counter,
    Target,
    Depth,
    Vertices,
    Indices,
    Arguments,
    Count,
    Copy,
    Structure,
    Barrier,
}

impl Via {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Constants => "cbv",
            Self::Read => "srv",
            Self::Unordered => "uav",
            Self::Counter => "counter",
            Self::Target => "rtv",
            Self::Depth => "dsv",
            Self::Vertices => "vb",
            Self::Indices => "ib",
            Self::Arguments => "args",
            Self::Count => "count",
            Self::Copy => "copy",
            Self::Structure => "rtas",
            Self::Barrier => "barrier",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Touch {
    pub(crate) place: Place,
    pub(crate) via: Via,
    pub(crate) reads: bool,
    pub(crate) writes: bool,
    /// The step names an address without a length: the range goes to the end of the buffer there.
    pub(crate) open: bool,
    /// The step leaves nothing of what was there before.
    pub(crate) whole: bool,
}

impl Touch {
    pub(crate) const fn new(place: Place, via: Via, reads: bool, writes: bool) -> Self {
        Self { place, via, reads, writes, open: false, whole: false }
    }
}

/// Why a step's reach is not known.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Reach {
    /// It picks views from the whole heap by an index of its own.
    Heap,
    /// It picks entries of a table nothing describes.
    Table,
    /// It goes to addresses it computes.
    Address,
    /// It goes to every ray tracing structure below or in the heap.
    Structures,
    /// It names a view or an address whose memory could not be found.
    Lost,
}

impl Reach {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Heap => "heap",
            Self::Table => "table",
            Self::Address => "address",
            Self::Structures => "structures",
            Self::Lost => "lost",
        }
    }
}

/// Memory a step may touch that is not known: counted, never guessed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Unknown {
    pub(crate) why: Reach,
    /// The heap's, table's or view's address.
    pub(crate) at: u64,
    pub(crate) reads_buffers: bool,
    pub(crate) reads_images: bool,
    pub(crate) writes_buffers: bool,
    pub(crate) writes_images: bool,
}

impl Unknown {
    pub(crate) const fn structures(at: u64) -> Self {
        Self { why: Reach::Structures, at, reads_buffers: false, reads_images: false, writes_buffers: false, writes_images: false }
    }

    pub(crate) const fn touches_nothing(self) -> bool {
        !(self.reads_buffers || self.reads_images || self.writes_buffers || self.writes_images)
    }
}

fn shape_of(words: &[u32; 14]) -> [u32; 6] {
    // dimension, width, height, then depth or slices and mips in one word, format.
    [words[0], words[4], words[6], words[7] & 0xffff, words[7] >> 16, words[8]]
}

fn image(at: u64, len: u64, words: &[u32; 14], part: Images) -> Place {
    Place::Image { at, len, shape: shape_of(words), part }
}

/// The title textures behind host images, as far as the recording has met them.
static IMAGES: Mutex<Option<crate::host::FastMap<ImageId, (u64, u64, [u32; 14])>>> = Mutex::new(None);

pub(crate) fn image_place(resource: This, part: Images) -> Option<Place> {
    let (at, len, words) = crate::resource::texture_extent(resource)?;
    if let Some(host) = crate::resource::host_copy_made(resource) {
        IMAGES.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(host.image, (at, len, words));
    }
    Some(image(at, len, &words, part))
}

/// The title memory a host image is the copy of.
pub(crate) fn host_image_place(host: ImageId, part: Images) -> Option<Place> {
    let images = IMAGES.lock().unwrap_or_else(|e| e.into_inner());
    let (at, len, words) = images.as_ref()?.get(&host)?;
    Some(image(*at, *len, words, part))
}

/// The host buffers that are copies of title memory, by where that begins.
pub(crate) type Shadows = crate::host::FastMap<vesuvite_gpu_abi::BufferId, (u64, u64)>;

/// The title memory one side of a copy is the copy of, else the host's own.
pub(crate) fn copied(end: CopyEnd, shadows: &Shadows) -> Place {
    match end {
        CopyEnd::Buffer { buffer, at, bytes } => match shadows.get(&buffer) {
            Some(&(start, len)) if at < len => Place::Buffer { at: start + at, len: bytes.min(len - at) },
            _ => Place::Host { handle: buffer.raw(), at, len: bytes },
        },
        CopyEnd::Image { image, subresource } => host_image_place(image, Images::WHOLE)
            .map(|place| with_subresource(place, subresource))
            .unwrap_or(Place::Host { handle: image.raw() | 1 << 63, at: u64::from(subresource), len: 1 }),
    }
}

pub(crate) fn of_buffer(resource: This, offset: u64, len: u64) -> Option<Place> {
    let (data, size) = crate::resource::buffer_bytes(resource)?;
    let len = len.min(size.checked_sub(offset)?);
    (len > 0).then_some(Place::Buffer { at: data as u64 + offset, len })
}

/// A subresource index of `resource` as mips, slices and planes.
pub(crate) fn of_texture(resource: This, subresource: u32) -> Option<Place> {
    Some(with_subresource(image_place(resource, Images::WHOLE)?, subresource))
}

/// `place` cut to one subresource of it.
fn with_subresource(place: Place, subresource: u32) -> Place {
    let Place::Image { at, len, shape, .. } = place else { return place };
    let [dimension, _, _, slices, mips, _] = shape;
    const TEXTURE_3D: u32 = 4;
    let (mips, slices) = (mips.max(1), if dimension == TEXTURE_3D { 1 } else { slices.max(1) });
    let part = Images {
        mips: (subresource % mips, 1),
        slices: (subresource / mips % slices, 1),
        planes: (subresource / mips / slices, 1),
    };
    Place::Image { at, len, shape, part }
}

/// The subresources a texture view shows, from its description's words.
fn shown(view: &[u32; 10], unordered: bool) -> Images {
    const ONE: (u32, u32) = (0, 1);
    let cubes = |n: u32| if n == ALL { ALL } else { n.saturating_mul(6) };
    let (mips, slices, plane) = match (view[1], unordered) {
        (2, false) | (8, false) => ((view[4], view[5]), (0, ALL), 0),
        (4, false) => ((view[4], view[5]), ONE, view[6]),
        (3, false) => ((view[4], view[5]), (view[6], view[7]), 0),
        (5, false) => ((view[4], view[5]), (view[6], view[7]), view[8]),
        (7, false) => (ONE, (view[4], view[5]), 0),
        (9, false) => ((view[4], view[5]), (0, 6), 0),
        (10, false) => ((view[4], view[5]), (view[6], cubes(view[7])), 0),
        (6, _) => (ONE, ONE, 0),
        (2, true) => ((view[2], 1), ONE, 0),
        (4, true) => ((view[2], 1), ONE, view[3]),
        (3, true) => ((view[2], 1), (view[3], view[4]), 0),
        (5, true) => ((view[2], 1), (view[3], view[4]), view[5]),
        (7, true) => (ONE, (view[2], view[3]), 0),
        // A volume's depth slices are one subresource.
        (8, true) => ((view[2], 1), (0, ALL), 0),
        _ => return Images::WHOLE,
    };
    Images { mips, slices, planes: (plane, 1) }
}

/// The image a view shows; `None` for a buffer's and for one without a texture.
pub(crate) fn image_of(view: &View) -> Option<Place> {
    let part = |words: Option<&[u32; 10]>, unordered| words.map_or(Images::WHOLE, |w| shown(w, unordered));
    match view {
        View::Shader(r, words) => image_place(*r as This, part(words.as_ref(), false)),
        View::Unordered(r, _, words) => image_place(*r as This, part(words.as_ref(), true)),
        View::Placed(unordered, resource, desc) => {
            let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let len = if crate::mips::is_handle(at) { 1 } else { crate::resource::placed_bytes_from(resource, crate::resource::first_mip(desc))? };
            Some(image(at, len, resource, shown(desc.first_chunk()?, *unordered)))
        }
        _ => None,
    }
}

/// Every plane of a depth format's image when `stencil` is part of it.
pub(crate) fn depth_planes(format: u32) -> (u32, u32) {
    const WITH_STENCIL: [u32; 4] = [19, 20, 44, 45];
    debug_assert!(WITH_STENCIL.iter().all(|&f| vesuvite_gpu_abi::is_depth_dxgi(DxgiFormat(f))));
    if WITH_STENCIL.contains(&format) { (0, 2) } else { (0, 1) }
}

/// Adds what a shader reads or writes through `view`, or says that its memory is not known; `stores` is whether the shader writes buffers and images.
pub(crate) fn push_view(view: &View, stores: (bool, bool), touches: &mut Vec<Touch>, unknown: &mut Vec<Unknown>) {
    let unordered = matches!(view, View::Unordered(..) | View::Placed(true, ..));
    match of_view(view, stores) {
        Some(found) => touches.extend(found),
        None => unknown.push(Unknown {
            why: Reach::Lost,
            at: match view {
                View::Shader(r, _) | View::Unordered(r, ..) => *r as u64,
                View::Placed(_, _, desc) => u64::from(desc[10]) | u64::from(desc[11]) << 32,
                _ => 0,
            },
            reads_buffers: true,
            reads_images: true,
            writes_buffers: unordered && stores.0,
            writes_images: unordered && stores.1,
        }),
    }
}

/// What a shader reads or writes through `view`: nothing through a null view or a sampler, `None` when its memory cannot be found.
pub(crate) fn of_view(view: &View, (stores_buffers, stores_images): (bool, bool)) -> Option<Vec<Touch>> {
    if let Some(at) = crate::descriptor::structure_address(view) {
        return Some(if at == 0 { Vec::new() } else { vec![Touch::new(Place::Structure { at }, Via::Structure, true, false)] });
    }
    let unordered = matches!(view, View::Unordered(..) | View::Placed(true, ..));
    let via = if unordered { Via::Unordered } else { Via::Read };
    match view {
        View::Sampler(_) | View::ConsoleSampler(_) => return Some(Vec::new()),
        View::Constant(at, len) => {
            let place = Place::Buffer { at: *at, len: u64::from(*len) };
            return Some(if *at == 0 || *len == 0 { Vec::new() } else { vec![Touch::new(place, Via::Constants, true, false)] });
        }
        View::Shader(0, _) | View::Unordered(0, ..) => return Some(Vec::new()),
        _ => {}
    }
    if !view.is_buffer() || matches!(view, View::Placed(true, resource, _) if resource[0] != 1) {
        return image_of(view).map(|place| vec![Touch::new(place, via, true, unordered && stores_images)]);
    }
    let (at, len) = match (crate::descriptor::host::buffer_range(view), view) {
        (Some(range), _) => range,
        (None, View::Shader(r, None) | View::Unordered(r, _, None)) => crate::resource::buffer_bytes(*r as This).map(|(data, len)| (data as u64, len))?,
        // A view past its buffer's end is made null.
        (None, _) => return crate::descriptor::host::buffer_extent(view).map(|_| Vec::new()),
    };
    let mut found = Vec::new();
    if len > 0 {
        found.push(Touch::new(Place::Buffer { at, len }, via, true, unordered && stores_buffers));
    }
    if let View::Unordered(_, counter, words) = view
        && *counter != 0
    {
        let offset = words.map_or(0, |w| u64::from(w[6]) | u64::from(w[7]) << 32);
        found.push(Touch::new(of_buffer(*counter as This, offset, 4)?, Via::Counter, true, stores_buffers));
    }
    Some(found)
}
