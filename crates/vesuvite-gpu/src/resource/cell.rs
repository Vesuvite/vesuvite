//! The image of one title texture object, for readers that must not follow the title's pointer: a [`ObjectCell`] outlives its object and says so once it ended.

use std::sync::{Arc, Mutex, MutexGuard};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::*;

/// One object of the title's. Never given out twice: a new object at an old pointer has another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CellId(u64);

/// What an object's cell holds at the moment.
#[derive(Clone)]
pub(crate) enum CellImage {
    /// Its first use makes it ([`hosted`]).
    NotMade,
    /// The host refused to make it, and is not asked again.
    Refused,
    Made {
        made: Made,
        /// Of an object at a loaded handle: the handle's texture, whose copy may not be queued yet. Of any other object the fill was queued before the cell got the image.
        handle: Option<Arc<crate::texevents::Hosted>>,
    },
    /// The title released the object.
    Ended,
}

/// The host side of one title texture object, as [`hosted`] and the object's end leave it.
///
/// Its three writers ([`Self::made`], [`Self::refused`], [`Self::end`]) each write the state under the cell's own lock, a leaf, and then note the object's key: the numbers of its views, and of placed views at its memory, are asked again. The end is the last state: a thread that makes the image of an object it found in the table of textures may get here behind it.
pub(crate) struct ObjectCell {
    id: CellId,
    image: Mutex<CellImage>,
}

impl ObjectCell {
    pub(super) fn new() -> Arc<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Arc::new(Self { id: CellId(NEXT.fetch_add(1, Relaxed)), image: Mutex::new(CellImage::NotMade) })
    }

    pub(crate) fn id(&self) -> CellId {
        self.id
    }

    /// What it holds now. Takes the cell's lock alone; any thread, with any lock.
    pub(crate) fn image(&self) -> CellImage {
        self.lock().clone()
    }

    fn lock(&self) -> MutexGuard<'_, CellImage> {
        self.image.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Leaves the end as it is. Whether the object had not ended.
    fn becomes(&self, state: CellImage) -> bool {
        let mut image = self.lock();
        if matches!(*image, CellImage::Ended) {
            // `state` is dropped past the lock.
            drop(image);
            return false;
        }
        let last = std::mem::replace(&mut *image, state);
        drop(image);
        drop(last);
        self.changed();
        true
    }

    /// Its image is made and its fill, if it has one, queued; `false` if the object ended meanwhile, and nobody is to use the image. Under the lock of [`Hosted::made`], or before the object is handed out.
    pub(super) fn made(&self, made: &Made, handle: Option<Arc<crate::texevents::Hosted>>) -> bool {
        self.becomes(CellImage::Made { made: made.clone(), handle })
    }

    /// The host has no image for it. Under the lock of [`Hosted::made`].
    pub(super) fn refused(&self) {
        self.becomes(CellImage::Refused);
    }

    /// Its object is released: the first thing the object's drop does, so before its pointer or its memory can be anyone else's.
    pub(super) fn end(&self) {
        let last = std::mem::replace(&mut *self.lock(), CellImage::Ended);
        // Past the lock. The object still holds the image itself, and retires it behind the lists that name it.
        drop(last);
        self.changed();
    }

    /// Any thread, any lock but the cell's own.
    fn changed(&self) {
        crate::descriptor::cardrec::changed(crate::descriptor::cardrec::now::Key::Object(self.id));
    }
}

/// The cell of texture `this`; none for null and buffers. `this` must be alive: the title's own call that names it, or a table it leaves before it is freed.
pub(crate) fn cell_of(this: This) -> Option<Arc<ObjectCell>> {
    (!this.is_null() && resource(this).desc.dimension != BUFFER).then(|| Arc::clone(&resource(this).host.cell))
}

/// The cell of the texture made for views of description `desc` placed at `address` ([`texture_at`]), if one is made. Takes that table's lock, makes nothing.
pub(crate) fn placed_cell(address: u64, desc: &[u32; 14]) -> Option<Arc<ObjectCell>> {
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    map.get(&(address, placed_desc_key(desc))).and_then(|placed| cell_of(placed.this()))
}
