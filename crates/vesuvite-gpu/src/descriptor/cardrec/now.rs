//! Which image a view of an image or ray structure shows at the moment, worked out from the state alone (`step2-spec.md` 3.3).
//!
//! [`now`] makes no image and no object, sets no mark of today's path and follows no pointer of the title. It reads state only through [`Look`], which lists the number under a state's key before it reads the state: a change after the read finds the number in the list.
//!
//! Locks: the caller holds lock C, whose lists the look writes. The look takes, one at a time and none while another is held, a shard of the texture registry, the tables of the title's objects by address, the table of the textures made for placed views, a cell, and the map of ray structures.

use std::sync::Arc;

use vesuvite_core::invariant_failed;
use vesuvite_gpu_abi::{AccelStructHandle, DescHeapHandle, HostBackend, ImageId, ImageUavDesc};

use crate::descriptor::host::{read_in_set, written_in_set, PlacedNames, SlotMeta, TextureSide, placed_address, placed_names, srv_texture_on, uav_image_on, view_backend, written_image};
use crate::descriptor::{View, structure_address};
use crate::object::This;
use crate::resource::{CellId, CellImage, HostTexture, Made, ObjectCell, castable, cell_of, placed_cell};
use crate::rt::Top;
use crate::texevents::{Hosted, Miss};

#[cfg(test)]
#[path = "now_tests.rs"]
mod now_tests;

/// A state an answer rests on. Whoever changes one writes it first, then notes its key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Key {
    /// What lies at a title address, or behind a mip handle: the registry's entry, the title's objects, the textures made for placed views.
    At(u64),
    /// An object's cell ([`ObjectCell`]), and which of its images holds the stencil (`StencilHome`).
    Object(CellId),
    /// Whether the first copy into a texture of the title's events is queued (`Hosted::set_sent`).
    Upload(TextureId),
    /// The ray structure built at a title address.
    Structure(u64),
}

/// A texture of the title's events. A later texture may get the id of one that is gone: a number still listed for the old one is asked once more than needed, and answers the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TextureId(usize);

impl TextureId {
    pub(crate) fn of(hosted: &Hosted) -> Self {
        Self(std::ptr::from_ref(hosted) as usize)
    }

    /// The low three bits are 0.
    pub(crate) fn bits(self) -> u64 {
        const { assert!(align_of::<Hosted>() >= 8) };
        self.0 as u64
    }
}

/// The only way to the state, for one question about one number.
pub(crate) struct Look<'a> {
    list: &'a mut dyn FnMut(Key),
    /// What was looked at and is not in the answer. Its last use may end an image, which takes the submit lock: the caller drops it once lock C is let go.
    pub(crate) spent: Vec<CellImage>,
}

impl<'a> Look<'a> {
    /// `list` puts the number that is asked for under a key, at once and in the hold of C the answer is stored in. It may be given a key twice.
    pub(crate) fn new(list: &'a mut dyn FnMut(Key)) -> Self {
        Self { list, spent: Vec::new() }
    }

    /// What the placed `view` of a texture names.
    fn placed(&mut self, view: &View, address: u64) -> Option<PlacedNames<Option<Arc<ObjectCell>>>> {
        (self.list)(Key::At(address));
        placed_names(view, cell_of)
    }

    /// The registry's texture for `view`, with the view's words for the levels its image holds.
    fn entry(&mut self, view: &View, address: u64) -> Result<(Arc<Hosted>, [u32; 10]), Miss> {
        (self.list)(Key::At(address));
        crate::texevents::find(view)
    }

    /// The texture made for views of description `desc` placed at `address`.
    fn own(&mut self, address: u64, desc: &[u32; 14]) -> Option<Arc<ObjectCell>> {
        (self.list)(Key::At(address));
        placed_cell(address, desc)
    }

    fn image(&mut self, cell: &ObjectCell) -> CellImage {
        (self.list)(Key::Object(cell.id()));
        cell.image()
    }

    /// Which of the images `made` of `cell` a shader view `words` shows: the one that holds the stencil it names, if it names one.
    fn read(&mut self, cell: &ObjectCell, made: Made, words: Option<&[u32; 10]>) -> TextureSide {
        (self.list)(Key::Object(cell.id()));
        TextureSide::shader(made, words)
    }

    /// Whether the first copy into `hosted` stands before the lists of the next submission.
    fn sent(&mut self, hosted: &Hosted) -> bool {
        (self.list)(Key::Upload(TextureId::of(hosted)));
        crate::texevents::copy_sent(hosted)
    }

    fn structure(&mut self, address: u64) -> Option<Top> {
        (self.list)(Key::Structure(address));
        crate::rt::top_at(address)
    }
}

/// How a view uses the image of a title object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Use {
    /// The view's words on that image.
    Reads(Option<[u32; 10]>),
    Writes(ImageUavDesc),
}

/// The image of a title object that a view shows. Keeps it, and all the object has on the host.
#[derive(Clone)]
pub(crate) struct ShownObject {
    /// The object's own image, or a twin's.
    pub(crate) image: Arc<HostTexture>,
    /// The object's own image and its twins, as its cell had them.
    pub(crate) whole: CellImage,
    on: Use,
}

/// What a view shows. A slot that shows it keeps this.
#[derive(Clone)]
pub(crate) enum ShownImage {
    /// A texture of the title's events, and the view's words for the levels its image holds.
    Event {
        #[allow(dead_code)] // Keeps the image.
        hosted: Arc<Hosted>,
        image: ImageId,
        words: [u32; 10],
    },
    Object(ShownObject),
    Structure(Top),
}

/// What a slot shows, to find a slot again by it and the view's key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ShownId {
    Image(ImageId),
    Structure(AccelStructHandle),
}

#[cfg(test)]
impl ShownObject {
    /// A shader view `words` of a title object made as `made`, which shows `image` of it.
    pub(crate) fn test_reads(image: Arc<HostTexture>, made: Made, words: Option<[u32; 10]>) -> Self {
        Self { image, whole: CellImage::Made { made, handle: None }, on: Use::Reads(words) }
    }
}

/// What a slot shows and how, to compare with today's slots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Said {
    /// An image or structure, and the view's words on it.
    Reads(ShownId, Option<[u32; 10]>),
    Writes(ShownId, ImageUavDesc),
}

impl ShownImage {
    pub(super) fn said(&self) -> Said {
        match self {
            Self::Event { words, .. } => Said::Reads(self.id(), Some(*words)),
            Self::Object(ShownObject { on: Use::Reads(words), .. }) => Said::Reads(self.id(), *words),
            Self::Object(ShownObject { on: Use::Writes(desc), .. }) => Said::Writes(self.id(), *desc),
            Self::Structure(_) => Said::Reads(self.id(), None),
        }
    }

    pub(crate) fn id(&self) -> ShownId {
        match self {
            Self::Event { image, .. } => ShownId::Image(*image),
            Self::Object(shown) => ShownId::Image(shown.image.image),
            Self::Structure(top) => ShownId::Structure(top.handle()),
        }
    }

    /// Whether a slot made of this shows what one made of `other`, for the same view, would.
    pub(crate) fn same_view(&self, other: &Self) -> bool {
        self.id() == other.id()
            && match (self, other) {
                (Self::Event { words, .. }, Self::Event { words: others, .. }) => words == others,
                (Self::Object(shown), Self::Object(other)) => shown.on == other.on,
                (Self::Structure(_), Self::Structure(_)) => true,
                _ => false,
            }
    }

    /// Whether its image may be filled by an upload of a title object that is only queued (`texevents::take_objects`). A copy into any other stands on the card's queue already: an object at a loaded handle too is shown only once the handle's copy does.
    pub(crate) fn fill_may_wait(&self) -> bool {
        matches!(self, Self::Object(shown) if !matches!(shown.whole, CellImage::Made { handle: Some(_), .. }))
    }

    /// A slot shows it for `view` from now on. If shaders write a twin through it, the twin is told, which the title's barriers go by; but of a placed view only the bind that uses it tells ([`Self::note_bound`]). Any lock.
    pub(super) fn note_shown(&self, view: &View) {
        let Some((twin, written)) = self.written_twin() else { return };
        if matches!(view, View::Placed(..)) {
            twin.shown_untold(written, view);
        } else {
            twin.note_written_by_views(written);
        }
    }

    /// A bind uses it through a table that names it, for a stage that writes images; which of the table's entries it writes nobody knows.
    pub(crate) fn note_bound(&self) {
        if let Some((twin, written)) = self.written_twin() {
            twin.note_written_by_views(written);
        }
    }

    /// The twin of a depth texture that shaders write through it, and the image they write.
    fn written_twin(&self) -> Option<(&crate::resource::Twin, ImageId)> {
        match self {
            Self::Object(ShownObject { image, whole: CellImage::Made { made, .. }, on: Use::Writes(_) }) => Some((made.1.as_deref()?, image.image)),
            _ => None,
        }
    }

    /// Whether final `slot` shows it alone, as [`Self::write`] writes it; `None`: the set cannot tell, and never can of a ray structure.
    pub(super) fn in_set(&self, backend: &dyn HostBackend, slot: u32) -> Option<bool> {
        match self {
            Self::Event { image, words, .. } => read_in_set(backend, slot, *image, Some(words), &[]),
            Self::Object(ShownObject { image, on: Use::Reads(words), .. }) => read_in_set(backend, slot, image.image, words.as_ref(), image.casts()),
            Self::Object(ShownObject { image, on: Use::Writes(desc), .. }) => written_in_set(backend, slot, image.image, *desc),
            Self::Structure(_) => None,
        }
    }

    /// Writes slot `slot` of `heap` from what the answer carries: no second look, and no mark on a twin ([`Self::note_shown`]). `None`: the view does not fit the image or the backend refused it (said and counted there). Any thread, any lock; nobody else may use the slot yet.
    pub(in crate::descriptor) fn write(&self, heap: DescHeapHandle, slot: u32) -> Option<SlotMeta> {
        let backend = view_backend()?;
        match self {
            Self::Event { image, words, .. } => crate::descriptor::host::write_event_srv_image_meta(backend, heap, slot, *image, words)
                .map(|words| SlotMeta::Image { words, atomic: true }),
            Self::Object(ShownObject { image, on, .. }) => match on {
                Use::Reads(words) => srv_texture_on(backend, Arc::clone(image), words.as_ref(), heap, slot),
                Use::Writes(desc) => uav_image_on(backend, Arc::clone(image), *desc, heap, slot),
            }
            .map(|made| made.meta),
            Self::Structure(top) => top.write(backend, heap, slot).map(|_| SlotMeta::Structure { atomic: true }),
        }
    }
}

#[cfg(test)]
impl ShownImage {
    /// [`Self::write`], for tests outside the descriptor modules.
    pub(crate) fn test_write(&self, heap: DescHeapHandle, slot: u32) -> bool {
        self.write(heap, slot).is_some()
    }
}

/// Why a view shows nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// The title released the object.
    Ended,
    /// The host has no image for it.
    Refused,
    /// The registry has no texture for the view.
    NoTexture(Miss),
    /// The host traces no rays. A structure is built only once it does, and its build notes its key.
    NoRays,
    /// The view is not of an image: a caller's mistake.
    NotAnImage,
}

/// The answer.
pub(crate) enum Now {
    /// Every list submitted from here on finds the image filled.
    Show(ShownImage),
    /// The copy into its image, this one's, is not queued yet: what was shown stays.
    Keep(Arc<Hosted>),
    /// Its image, or the texture made for the placed view, is not made: what was shown stays, and a fill that needs it has it made.
    NotMade,
    Gone(Why),
}

/// The cell of the object `view` names by pointer, for [`now`]. In the title's call that writes the view, on its thread: only there the object is sure to live, all others ask `descriptor::view_behind`. The number keeps the cell and not the pointer.
pub(crate) fn named_cell(view: &View) -> Option<Arc<ObjectCell>> {
    match view {
        _ if structure_address(view).is_some() => None,
        View::Shader(r, _) | View::Unordered(r, ..) => cell_of(*r as This),
        _ => None,
    }
}

/// What `view`, of an image or ray structure, shows now. `cell` is its [`named_cell`]. Under lock C, in the hold in which the answer is stored; makes nothing.
pub(crate) fn now(view: &View, cell: Option<&Arc<ObjectCell>>, look: &mut Look) -> Now {
    if let Some(address) = structure_address(view) {
        return look.structure(address).map_or(Now::Gone(Why::NoRays), |top| Now::Show(ShownImage::Structure(top)));
    }
    match (view, cell) {
        (View::Shader(_, words), Some(cell)) => object(cell, false, words.as_ref(), look),
        (View::Unordered(_, _, words), Some(cell)) => object(cell, true, words.as_ref(), look),
        (View::Placed(unordered, resource, desc), _) => placed(view, *unordered, resource, desc, look),
        _ => not_an_image(view),
    }
}

fn not_an_image(view: &View) -> Now {
    invariant_failed!("gpu.cardrec", "not_an_image", "asked which image {view:?} shows");
    Now::Gone(Why::NotAnImage)
}

fn placed(view: &View, unordered: bool, resource: &[u32; 14], desc: &[u32; 16], look: &mut Look) -> Now {
    let address = placed_address(desc);
    let words = desc.first_chunk();
    match look.placed(view, address) {
        None => return not_an_image(view),
        Some(PlacedNames::Event) => return event(view, address, look),
        Some(PlacedNames::Target(Some(cell))) => return object(&cell, unordered, words, look),
        // Only its image says whether it can be seen in the format.
        Some(PlacedNames::Cast(Some(cell), format)) => {
            let image = look.image(&cell);
            let another = match &image {
                CellImage::Made { made, .. } => !castable(&made.0, format),
                CellImage::Refused => true,
                CellImage::NotMade | CellImage::Ended => false,
            };
            if !another {
                return shown(&cell, image, unordered, words, look);
            }
            look.spent.push(image);
        }
        // The tables hold textures only, and each has a cell.
        Some(PlacedNames::Target(None) | PlacedNames::Cast(None, _)) => return not_an_image(view),
        Some(PlacedNames::Own(_)) => {}
    }
    match look.own(address, resource) {
        Some(cell) => object(&cell, unordered, words, look),
        None => Now::NotMade,
    }
}

fn event(view: &View, address: u64, look: &mut Look) -> Now {
    let (hosted, words) = match look.entry(view, address) {
        Ok(found) => found,
        Err(miss) => return Now::Gone(Why::NoTexture(miss)),
    };
    if !look.sent(&hosted) {
        return Now::Keep(hosted);
    }
    // A copy is sent only after its image was made or refused, for good, so neither needs a key.
    match hosted.made() {
        Some(&image) => Now::Show(ShownImage::Event { hosted, image, words }),
        None if hosted.unmade() => Now::Gone(Why::Refused),
        None => {
            invariant_failed!("gpu.cardrec", "sent_unmade", "{}: sent before its image was made", hosted.said());
            Now::Keep(hosted)
        }
    }
}

fn object(cell: &ObjectCell, writes: bool, words: Option<&[u32; 10]>, look: &mut Look) -> Now {
    let image = look.image(cell);
    shown(cell, image, writes, words, look)
}

/// The answer for a view of the object of `cell`, whose image was found to be `image`.
fn shown(cell: &ObjectCell, image: CellImage, writes: bool, words: Option<&[u32; 10]>, look: &mut Look) -> Now {
    let (made, handle) = match &image {
        CellImage::NotMade => return Now::NotMade,
        CellImage::Refused => return Now::Gone(Why::Refused),
        CellImage::Ended => return Now::Gone(Why::Ended),
        CellImage::Made { made, handle } => (made.clone(), handle.clone()),
    };
    if let Some(handle) = handle
        && !look.sent(&handle)
    {
        look.spent.push(image);
        return Now::Keep(handle);
    }
    let (shows, on) = if writes {
        let (_, shows, desc) = written_image(&made.0, made.1.as_deref(), words);
        (shows, Use::Writes(desc))
    } else {
        let own = Arc::clone(&made.0);
        let side = look.read(cell, made, words);
        (side.shown().map_or(own, Arc::clone), Use::Reads(side.words_on_shown(words)))
    };
    Now::Show(ShownImage::Object(ShownObject { image: shows, whole: image, on }))
}
