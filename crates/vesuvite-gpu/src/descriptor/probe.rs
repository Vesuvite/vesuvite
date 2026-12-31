//! Every view slot of the title's shader-visible heaps as it stands: its record, and what the final set shows for it (`crate::texprobe`, `crate::slotguard`).

use super::*;

pub(crate) struct SlotSeen {
    pub(crate) handle: u64,
    pub(crate) index: u32,
    /// The word where the record's tag is, and the view it names, if it does.
    pub(crate) tag: u32,
    pub(crate) view: Option<View>,
    /// The record's key, which means nothing without the view's tag.
    pub(crate) key: u64,
    /// The slot of the final set the record names; `None` without records.
    pub(crate) slot: Option<u32>,
}

/// What shaders that read records find for a slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shown {
    /// A run without records: there is no final set.
    NoRecords,
    Null,
    Image(vesuvite_gpu_abi::ImageId),
    /// Memory, or a ray structure.
    Other,
}

/// How what a slot's view names stands at the look, whatever the slot shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stands {
    /// The view ended: the title released what it names.
    ViewGone,
    /// It is of memory or of a ray structure, no texture.
    NoTexture,
    /// The registry of the title's events has no such texture, and why.
    Unknown(crate::texevents::Miss),
    /// A texture object, or the texture made for such placed views: without an image a slot could show, and why, or with one.
    NoImage(&'static str),
    HasImage,
}

impl SlotSeen {
    /// How what the view names stands now. Makes nothing and follows no pointer of the title. Expects: the record's tag was a view's.
    pub(crate) fn stands(&self) -> Stands {
        use cardrec::now::{Look, Now, Why, now};
        let Some(behind) = view_behind(self.key) else { return Stands::ViewGone };
        if !matches!(behind.shows, cardrec::record::Shows::Image) || structure_address(&behind.view).is_some() {
            return Stands::NoTexture;
        }
        match now(&behind.view, behind.cell.as_ref(), &mut Look::new(&mut |_| ())) {
            Now::Show(_) => Stands::HasImage,
            Now::NotMade => Stands::NoImage("no image is made for it yet"),
            Now::Keep(_) => Stands::NoImage("the copy into its image is not queued yet"),
            Now::Gone(Why::Ended) => Stands::NoImage("the title released it"),
            Now::Gone(Why::Refused) => Stands::NoImage("the host refused its image"),
            Now::Gone(Why::NoTexture(miss)) => Stands::Unknown(miss),
            Now::Gone(Why::NoRays | Why::NotAnImage) => Stands::NoTexture,
        }
    }

    /// Whether shaders found null at the look; `None` without records.
    pub(crate) fn null(&self) -> Option<bool> {
        self.slot.map(cardrec::at_bind::shows_null)
    }

    /// What the final set shows in the slot the record named at the look. Reads nothing of the heap, which may be gone. Expects: as [`cardrec::at_bind::shown_in`].
    pub(crate) fn shown(&self) -> Shown {
        use cardrec::{at_bind, now::ShownId};
        match self.slot {
            None => Shown::NoRecords,
            Some(slot) if at_bind::shows_null(slot) => Shown::Null,
            Some(slot) => match at_bind::shown_in(slot).map(|(image, _)| image.id()) {
                Some(ShownId::Image(image)) => Shown::Image(image),
                Some(ShownId::Structure(_)) | None => Shown::Other,
            },
        }
    }
}

/// The slots `wanted` takes (by handle and the view the record names), over every shader-visible view heap.
pub(crate) fn slots(wanted: impl Fn(u64, Option<&View>) -> bool) -> Vec<SlotSeen> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::new();
    for &(start, end, at) in heaps.iter() {
        // SAFETY: a heap is in the list until it is dropped, which waits for the lock held here.
        let heap = unsafe { &*(at as *const Heap) };
        if heap.samplers() {
            continue;
        }
        let step = u64::from(increment(heap.desc.kind).unwrap_or(32));
        for (index, handle) in (start..end).step_by(step as usize).enumerate() {
            let [tag, i, generation] = read_key(handle, false);
            let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
            if !wanted(handle, view.as_ref()) {
                continue;
            }
            out.push(SlotSeen { handle, index: index as u32, tag, view, key: key_of(i, generation), slot: cardrec::at_bind::slot_at(handle) });
        }
    }
    out
}

/// Runs `look` with a reader of single slots (`None` for a handle outside every shader-visible view heap), no heap going away meanwhile.
pub(crate) fn with_slots<R>(look: impl FnOnce(&dyn Fn(u64) -> Option<SlotSeen>) -> R) -> R {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    look(&|handle| {
        let &(_, _, at) = heaps.iter().find(|&&(start, end, _)| (start..end).contains(&handle))?;
        // SAFETY: a heap is in the list until it is dropped, which waits for the lock held here.
        slot_of(unsafe { &*(at as *const Heap) }, handle)
    })
}

/// The key a record of `view` has.
#[cfg(test)]
pub(crate) fn test_key(view: &View) -> u64 {
    key_for(view)
}

const fn key_of(i: u32, generation: u32) -> u64 {
    (generation as u64) << 32 | i as u64
}

fn slot_of(heap: &Heap, handle: u64) -> Option<SlotSeen> {
    let index = heap.index(handle).filter(|_| !heap.samplers())?;
    let [tag, i, generation] = read_key(handle, false);
    let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
    Some(SlotSeen { handle, index, tag, view, key: key_of(i, generation), slot: cardrec::at_bind::slot_at(handle) })
}
