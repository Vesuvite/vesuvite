//! What the plain final set 0 last wrote in each slot: 32 bytes a slot (12 MiB for 393,216), as nobody can read a descriptor back from the driver. The slot's mark ([`super::SlotMasks`]) says which kind of words they are.
//!
//! Every way that changes what a slot shows goes through here:
//! - `PlainSet::show` writes buffers, typed views, images and ray structures one at a time;
//! - `PlainSet::flush` writes buffers from an outbox, null where no buffer holds them;
//! - `PlainSet::clear` nulls: the title's null views, freed pairs and images, and buffers that can end;
//! - `PlainSet::let_buffers_go` leaves the descriptor and says so in the mark alone.
//!
//! What ends without a write of its slot, a buffer or an image, is not told here: a check asks whether it lives.
//!
//! **No lock is needed.** A slot has one writer at a time, and is written only while no list that can reach it is open or runs. Whoever writes a slot opens it before the descriptor's write ([`Wrote::open`]) and closes it behind the last word and the slot's mark ([`Wrote::close`]). A check that reads beside a writer finds the slot open, or closed anew behind its look, and gets no answer ([`Wrote::unchanged`]).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release}, fence};

use ash::vk::{self, Handle as _};
use vesuvite_gpu_abi::ImageId;

/// A storage buffer descriptor's handle, offset, and byte length; null if no buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Named {
    pub(super) buffer: vk::Buffer,
    pub(super) offset: u64,
    pub(super) bytes: u64,
}

impl Named {
    pub(super) const NULL: Self = Self { buffer: vk::Buffer::null(), offset: 0, bytes: 0 };

    #[inline]
    pub(super) fn of(info: &vk::DescriptorBufferInfo) -> Self {
        if info.buffer == vk::Buffer::null() { Self::NULL } else { Self { buffer: info.buffer, offset: info.offset, bytes: info.range } }
    }
}

/// The views of an image a slot shows, null where it shows none, and that image if the writer said which.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Images {
    pub(super) sampled: vk::ImageView,
    pub(super) storage: vk::ImageView,
    pub(super) image: Option<ImageId>,
}

impl Images {
    pub(super) const NONE: Self = Self { sampled: vk::ImageView::null(), storage: vk::ImageView::null(), image: None };
}

/// The words of one slot, by what it shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Words {
    /// A storage buffer alone; null for a slot that shows nothing or a ray structure.
    Buffer(Named),
    /// A typed view's bytes and format. `buffer` is null if nobody named it.
    Typed(Named, vk::Format),
    Images(Images),
}

struct Slot {
    /// Odd from before the descriptor's write until the words and the mark are those of the new one; another even number behind it.
    change: AtomicU32,
    /// Of a typed view; of any other slot what the last typed one left.
    format: AtomicU32,
    /// Handle, offset, and bytes of a buffer; or the sampled view, the storage view, and the image.
    words: [AtomicU64; 3],
}

const _: () = assert!(size_of::<Slot>() == 32);

pub(super) struct Wrote(Box<[Slot]>);

impl Wrote {
    pub(super) fn new(slots: u32) -> Self {
        Self((0..slots).map(|_| Slot { change: AtomicU32::new(0), format: AtomicU32::new(0), words: [const { AtomicU64::new(0) }; 3] }).collect())
    }

    /// Before the descriptor of `slot` is written, by its one writer. `false`: it is open already, as it stands twice in one sending.
    #[inline]
    pub(super) fn open(&self, slot: u32) -> bool {
        let change = &self.0[slot as usize].change;
        let now = change.load(Relaxed);
        if !now.is_multiple_of(2) {
            return false;
        }
        change.store(now.wrapping_add(1), Relaxed);
        // No word stored from here on is seen without the odd number.
        fence(Release);
        true
    }

    /// Behind the words and the mark. Nothing if `slot` is closed.
    #[inline]
    pub(super) fn close(&self, slot: u32) {
        let change = &self.0[slot as usize].change;
        let now = change.load(Relaxed);
        if !now.is_multiple_of(2) {
            change.store(now.wrapping_add(1), Release);
        }
    }

    /// What `look` says of `slot`; `None` (cannot tell) if a write of it was on its way or came meanwhile, whatever `look` said.
    pub(super) fn unchanged<R>(&self, slot: u32, look: impl FnOnce() -> R) -> Option<R> {
        let change = &self.0[slot as usize].change;
        let before = change.load(Acquire);
        if !before.is_multiple_of(2) {
            return None;
        }
        let said = look();
        fence(Acquire);
        (change.load(Relaxed) == before).then_some(said)
    }

    /// The three words, each by itself.
    #[inline]
    pub(super) fn words(&self, slot: u32) -> &[AtomicU64; 3] {
        &self.0[slot as usize].words
    }

    #[inline]
    pub(super) fn set(&self, slot: u32, Named { buffer, offset, bytes }: Named) {
        self.store(slot, [buffer.as_raw(), offset, bytes]);
    }

    #[inline]
    fn store(&self, slot: u32, words: [u64; 3]) {
        for (to, word) in self.words(slot).iter().zip(words) {
            to.store(word, Relaxed);
        }
    }

    pub(super) fn say(&self, slot: u32, words: Words) {
        match words {
            Words::Buffer(named) => self.set(slot, named),
            Words::Typed(named, format) => {
                self.0[slot as usize].format.store(format.as_raw() as u32, Relaxed);
                self.set(slot, named);
            }
            Words::Images(Images { sampled, storage, image }) => self.store(slot, [sampled.as_raw(), storage.as_raw(), image.map_or(0, ImageId::raw)]),
        }
    }

    #[inline]
    pub(super) fn clear(&self, slot: u32) {
        self.set(slot, Named::NULL);
    }

    #[inline]
    pub(super) fn get(&self, slot: u32) -> Named {
        let [buffer, offset, bytes] = self.words(slot).each_ref().map(|word| word.load(Relaxed));
        Named { buffer: vk::Buffer::from_raw(buffer), offset, bytes }
    }

    /// Of a slot whose mark says a typed view.
    pub(super) fn typed(&self, slot: u32) -> (Named, vk::Format) {
        (self.get(slot), vk::Format::from_raw(self.0[slot as usize].format.load(Relaxed) as i32))
    }

    /// Of a slot whose mark says an image.
    pub(super) fn images(&self, slot: u32) -> Images {
        let [sampled, storage, image] = self.words(slot).each_ref().map(|word| word.load(Relaxed));
        Images { sampled: vk::ImageView::from_raw(sampled), storage: vk::ImageView::from_raw(storage), image: ImageId::from_raw(image) }
    }
}
