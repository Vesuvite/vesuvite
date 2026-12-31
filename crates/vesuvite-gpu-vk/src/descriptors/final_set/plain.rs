//! The final set 0 as a plain descriptor set (`VSV_VK_FINAL_SET=plain`), behind the same calls as the one in a descriptor buffer: the same slots, nulls and windows, written by `vkUpdateDescriptorSets`.
//!
//! The slots' rule is the one the specification asks for: a slot has one writer at a time, threads write different slots at once (UPDATE_AFTER_BIND), and one is written only while no list that can reach it is open or runs (UPDATE_UNUSED_WHILE_PENDING). A freed slot of a buffer that can end is nulled too, though PARTIALLY_BOUND would let it name one that is gone: a number no record gave then reads 0 and not freed memory. One of the title's graphics heap, as nearly all are, is left as it is: that buffer is made at the start and stays for the run (`resource/kept.rs`), and its descriptor stays until the slot's next view: there a wrong old number reads old bytes of the heap, and what a shader writes through it lands in the heap. A mark says that it was let go, so [`PlainSet::buffer_is`] finds a record that still names it.
//!
//! What each slot was last told to show is kept beside it ([`Wrote`]), for the checks in `shows.rs`.
//!
//! **With a second queue** the card's copy of the records must wait for the lists of both queues, or a pick there reads a slot written behind its submission.
//!
//! What a descriptor names here and not in a descriptor buffer: the buffer at an address, asked when the descriptor is written and kept from going until it is ([`ResourceStore::naming`]), and for a typed view a `VkBufferView`, which belongs to the slot and goes with what it shows.

use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use super::super::geometry::SET0_SCHEMA;
use super::super::helpers::set0_pool_sizes;
use super::super::raw::apply_classic;
use super::super::nulls::NULL_WRITES_MAX;
use super::wrote::{Images, Named, Words, Wrote};
use super::*;
use crate::resource::Naming;

static NO_BUFFER: FaultCounter = fault("no_buffer_there", "descriptors of memory in which no buffer of ours lies whole; the slot shows null there");
static FREED: FaultCounter = FaultCounter::new(FaultKind::Count, "vk.final_set", "slots_nulled").what("slots of the plain final set 0 that were nulled as they were freed");
static LEFT: FaultCounter = FaultCounter::new(FaultKind::Count, "vk.final_set", "slots_left").what("freed slots of the plain final set 0 left as they are, as they show the title's graphics heap, which stays for the run");
pub(super) static CAME: FaultCounter =
    FaultCounter::new(FaultKind::Count, "vk.final_set", "buffer_came_later").what("descriptors of memory in which no buffer lay whole, and in which one does by now; the slot goes on showing null until its view is written again");
static NO_VIEW: FaultCounter = fault("typed_view_refused", "typed views the driver made no buffer view for; the slot shows null there");

/// A storage buffer descriptor on its way through an outbox: its address and its bytes.
pub(super) const WAITING: usize = 16;

pub(super) fn wait(addr: u64, range: u64, out: &mut [u8]) {
    out[..8].copy_from_slice(&addr.to_le_bytes());
    out[8..WAITING].copy_from_slice(&range.to_le_bytes());
}

fn waited(bytes: &[u8]) -> (u64, u64) {
    let word = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().expect("eight bytes"));
    (word(0), word(8))
}

pub(super) const BUFFER: SlotMask = SlotMask::STORAGE_BUFFER;
pub(super) const TYPED: SlotMask = SlotMask(SlotMask::UNIFORM_TEXEL.0 | SlotMask::STORAGE_TEXEL.0);
/// Beside [`BUFFER`]: that buffer stays for the run. A plain set seeds nothing, so the bit is free here.
const STAYS: SlotMask = SlotMask::SEEDED;
const STAYING: SlotMask = SlotMask(BUFFER.0 | STAYS.0);
/// Beside [`STAYING`]: the slot was let go, and no record names it any more. Samplers have no mark here.
const LET_GO: SlotMask = SlotMask::SAMPLER;
const BESIDE: SlotMask = SlotMask(STAYS.0 | LET_GO.0);
const NULL_BUFFER: vk::DescriptorBufferInfo = vk::DescriptorBufferInfo { buffer: vk::Buffer::null(), offset: 0, range: vk::WHOLE_SIZE };

/// Descriptors of one sending, by slot, and the nulls that go with them.
#[derive(Default)]
pub(super) struct Batch {
    slots: Vec<u32>,
    /// Address and bytes of each.
    waiting: Vec<(u64, u64)>,
    nulls: Vec<Set0Write>,
}

/// The runs of neighbouring slots in `slots`: where each starts there, and how long it is.
fn runs(slots: &[u32]) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
    let mut at = 0;
    std::iter::from_fn(move || {
        let start = at;
        let first = *slots.get(start)?;
        at += 1;
        while slots.get(at).is_some_and(|&slot| slot == first + (at - start) as u32) {
            at += 1;
        }
        Some(start..at)
    })
}

/// What a line about a slot cannot say.
const ANY_PROGRAM: &str = "Which programs read it is not known here: any may, by the number in the view's record";

/// Address and bytes.
type Memory = (u64, u64);

/// The memory of the slots that show null for want of a buffer. The caller keeps the record of such a view, so the slot stays null when a buffer comes: that is
/// counted here and no more. To write the slot then is not allowed, as lists that can reach it run, and a card may read half of the old descriptor.
#[derive(Default)]
struct Wanted {
    /// How many `by_slot` has, for a look without the lock.
    slots: AtomicUsize,
    /// Taken under [`ResourceStore::naming`] or alone, never the other way round.
    by_slot: Mutex<HashMap<u32, Vec<Memory>>>,
}

impl Wanted {
    fn change(&self, resources: &ResourceStore, change: impl FnOnce(&mut HashMap<u32, Vec<Memory>>)) {
        let mut all = self.by_slot.lock().unwrap_or_else(|e| e.into_inner());
        change(&mut all);
        self.slots.store(all.len(), Relaxed);
        resources.watch_new(!all.is_empty());
    }

    /// Under the `_naming` that found no buffer, so that none made since is missed.
    fn add(&self, _naming: &Naming<'_>, resources: &ResourceStore, slot: u32, memory: &[Memory]) {
        if !memory.is_empty() {
            self.change(resources, |all| all.entry(slot).or_default().extend(memory));
        }
    }

    /// `slot` is to show something else.
    fn forget(&self, resources: &ResourceStore, slot: u32) {
        // A slot has one writer at a time, who sees what the one before left.
        if self.slots.load(Relaxed) != 0 {
            self.change(resources, |all| _ = all.remove(&slot));
        }
    }

    /// Counts, once each, the descriptors whose memory a buffer made since holds whole.
    fn look(&self, resources: &ResourceStore) {
        if self.slots.load(Relaxed) == 0 {
            return;
        }
        let new = resources.take_new();
        if new.is_empty() {
            return;
        }
        let holder = |addr: u64, range: u64| new.iter().find(|&&(base, size, _)| addr.checked_sub(base).is_some_and(|offset| offset < size && range <= size - offset));
        self.change(resources, |all| {
            all.retain(|slot, memory| {
                memory.retain(|&(addr, range)| {
                    let came = holder(addr, range);
                    if let Some((base, size, maker)) = came {
                        note(&CAME, format_args!("slot {slot}: {range} bytes at {addr:#x}: a buffer that holds them has come, {size} bytes from {base:#x} ({maker}); the slot still shows null. {ANY_PROGRAM}"));
                    }
                    came.is_none()
                });
                !memory.is_empty()
            });
        });
    }
}

pub(super) struct PlainSet {
    device: Arc<VkDevice>,
    resources: Arc<ResourceStore>,
    pub(super) set: vk::DescriptorSet,
    pool: vk::DescriptorPool,
    pub(super) shown: SlotMasks,
    pub(super) wrote: Wrote,
    /// The null of every view array.
    nulls: ([Set0Write; NULL_WRITES_MAX], usize),
    /// The buffer views of a slot that shows a typed view. A leaf.
    views: Mutex<HashMap<u32, Vec<vk::BufferView>>>,
    wanted: Wanted,
    /// The one buffer that is never let go before the device; null if there is none.
    stays: vk::Buffer,
}

impl PlainSet {
    /// Null in every slot, `fallback` in every sampler, and the uniform windows of `heap`. Its caller destroys `layout`.
    pub(super) fn new(
        device: &Arc<VkDevice>,
        resources: &Arc<ResourceStore>,
        layout: vk::DescriptorSetLayout,
        slots: u32,
        nulls: ([Set0Write; NULL_WRITES_MAX], usize),
        fallback: vk::Sampler,
        heap: Option<GraphicsHeap>,
    ) -> BackendResult<Self> {
        for counter in [&NO_BUFFER, &CAME, &NO_VIEW, &FREED, &LEFT] {
            counter.register();
        }
        let raw = &device.raw;
        let counts = array_counts(device, slots);
        let mut sizes = set0_pool_sizes(counts, device.has_ray_query, 1);
        sizes.push(vk::DescriptorPoolSize::default().ty(vk::DescriptorType::UNIFORM_BUFFER).descriptor_count(WINDOWS));
        let info = vk::DescriptorPoolCreateInfo::default().flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND).max_sets(1).pool_sizes(&sizes);
        let pool = unsafe { raw.create_descriptor_pool(&info, None) }.map_err(|e| vk_err("create the final set 0's pool", e))?;
        let layouts = [layout];
        let info = vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts);
        let set = match unsafe { raw.allocate_descriptor_sets(&info) } {
            Ok(sets) => sets[0],
            Err(e) => {
                unsafe { raw.destroy_descriptor_pool(pool, None) };
                return Err(vk_err("allocate the final set 0", e));
            }
        };
        let this = Self {
            device: Arc::clone(device),
            resources: Arc::clone(resources),
            set,
            pool,
            shown: SlotMasks::new(slots as usize),
            wrote: Wrote::new(slots),
            nulls,
            views: Mutex::default(),
            wanted: Wanted::default(),
            stays: resources.kept_for_the_run().unwrap_or(vk::Buffer::null()),
        };
        this.fill(counts, fallback);
        this.windows(heap);
        Ok(this)
    }

    /// Before the set is shared: null in every view array, `fallback` in every sampler.
    fn fill(&self, counts: [u32; SET0_BINDINGS], fallback: vk::Sampler) {
        const ROW: u32 = 4096;
        let images = vec![vk::DescriptorImageInfo::default().sampler(fallback).image_layout(vk::ImageLayout::GENERAL); ROW as usize];
        let (buffers, views) = (vec![NULL_BUFFER; ROW as usize], vec![vk::BufferView::null(); ROW as usize]);
        let structures = vec![vk::AccelerationStructureKHR::null(); ROW as usize];
        for entry in SET0_SCHEMA {
            let ty = entry.descriptor_type(self.device.has_ray_query);
            let count = counts[entry.binding as usize];
            for first in (0..count).step_by(ROW as usize) {
                let n = ROW.min(count - first) as usize;
                let mut accel = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&structures[..n]);
                let at = vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(entry.binding).dst_array_element(first).descriptor_type(ty);
                let write = match ty {
                    vk::DescriptorType::SAMPLED_IMAGE | vk::DescriptorType::STORAGE_IMAGE | vk::DescriptorType::SAMPLER => at.image_info(&images[..n]),
                    vk::DescriptorType::STORAGE_BUFFER => at.buffer_info(&buffers[..n]),
                    vk::DescriptorType::UNIFORM_TEXEL_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER => at.texel_buffer_view(&views[..n]),
                    vk::DescriptorType::ACCELERATION_STRUCTURE_KHR => at.descriptor_count(n as u32).push_next(&mut accel),
                    other => unreachable!("set 0 has no array of {other:?}"),
                };
                unsafe { self.device.raw.update_descriptor_sets(&[write], &[]) };
            }
        }
    }

    fn windows(&self, heap: Option<GraphicsHeap>) {
        let buffer_of = |id| self.resources.get_buffer(id).map(|entry| entry.buffer);
        let (front, card) = heap.map_or((None, None), |heap| (heap.front.and_then(buffer_of), buffer_of(heap.buffer)));
        let infos: Vec<_> = (0..WINDOWS)
            .map(|i| {
                let Some(TitleRange { len, .. }) = window(i, heap) else { return NULL_BUFFER };
                let title = ROOM.at + u64::from(i) * WINDOW_STEP;
                let (part, start) = if HELD.holds(title, 1) { (front, HELD.at) } else { (card, CARD.at) };
                part.map_or(NULL_BUFFER, |buffer| vk::DescriptorBufferInfo { buffer, offset: title - start, range: len })
            })
            .collect();
        let dark = infos.iter().filter(|info| info.buffer == vk::Buffer::null()).count();
        if dark != 0 {
            note(&NO_WINDOWS, format_args!("{dark} of {WINDOWS} uniform windows are null: {heap:x?}"));
        }
        let write = vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(BIND_WINDOWS).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&infos);
        unsafe { self.device.raw.update_descriptor_sets(&[write], &[]) };
    }

    /// The buffer that holds `range` bytes at `addr`, as a descriptor names it; `None` (said, counted) if none does.
    fn named(naming: &Naming<'_>, slot: u32, addr: u64, range: u64) -> Option<(vk::Buffer, u64)> {
        match naming.at(addr, range) {
            Some((buffer, offset, _)) => Some((buffer, offset)),
            None => {
                note(&NO_BUFFER, format_args!("slot {slot}: {range} bytes at {addr:#x}, there: {}. {ANY_PROGRAM}", naming.there(addr)));
                None
            }
        }
    }

    /// `src` with what a plain descriptor names, and the bytes of a buffer it shows, or `None`: null. A view made for it goes into `views`, memory that lies in no buffer into `wanted`.
    fn resolved(&self, naming: &Naming<'_>, slot: u32, src: Set0Src, views: &mut Vec<vk::BufferView>, wanted: &mut Vec<Memory>) -> Option<(Set0Src, Named)> {
        let mut named = |addr, range| {
            let found = (addr != 0).then(|| Self::named(naming, slot, addr, range))?;
            if found.is_none() {
                wanted.push((addr, range));
            }
            found
        };
        match src {
            Set0Src::Buffer { buffer, addr, range, avail, .. } if buffer == vk::Buffer::null() => {
                let (buffer, offset) = named(addr, range)?;
                Some((Set0Src::Buffer { buffer, offset, range, avail, addr }, Named { buffer, offset, bytes: range }))
            }
            Set0Src::Texel { view, addr, range, format, .. } if view == vk::BufferView::null() => {
                let (buffer, offset) = named(addr, range)?;
                match self.resources.make_buffer_view(buffer, format, offset, range) {
                    Ok(view) => {
                        views.push(view);
                        Some((Set0Src::Texel { view, of: Some((buffer, offset)), addr, range, format }, Named { buffer, offset, bytes: range }))
                    }
                    Err(why) => {
                        note(&NO_VIEW, format_args!("slot {slot}: {format:?}, {range} bytes at {addr:#x}: {why}"));
                        None
                    }
                }
            }
            Set0Src::Buffer { buffer, offset, range, .. } => Some((src, Named { buffer, offset, bytes: range })),
            Set0Src::Texel { of: Some((buffer, offset)), range, .. } => Some((src, Named { buffer, offset, bytes: range })),
            Set0Src::Texel { of: None, .. } | Set0Src::Image { .. } | Set0Src::Accel { .. } | Set0Src::Sampler(_) => Some((src, Named::NULL)),
        }
    }

    fn null_writes(&self) -> &[Set0Write] {
        &self.nulls.0[..self.nulls.1]
    }

    /// The null of `slot` in each array of `stale`.
    fn nulls_over(&self, slot: u32, stale: SlotMask) -> impl Iterator<Item = Set0Write> + '_ {
        let writes = if stale.is_empty() { &[] } else { self.null_writes() };
        writes.iter().filter(move |null| !stale.intersect(SlotMask::of_view_binding(null.binding)).is_empty()).map(move |null| Set0Write { elem: slot, ..*null })
    }

    /// The views of `slot`, which showed `before`, are `views` now; those it had go. Behind the write that took them out of the set, and nobody reads the slot.
    fn views_now(&self, slot: u32, before: SlotMask, views: Vec<vk::BufferView>) {
        if views.is_empty() && before.intersect(TYPED).is_empty() {
            return;
        }
        let before = {
            let mut all = self.views.lock().unwrap_or_else(|e| e.into_inner());
            if views.is_empty() { all.remove(&slot) } else { all.insert(slot, views) }
        };
        for view in before.into_iter().flatten() {
            unsafe { self.device.raw.destroy_buffer_view(view, None) };
        }
    }

    /// `slot` shows `writes`, and null in every other array.
    pub(super) fn show(&self, slot: u32, writes: &[Set0Write]) {
        let naming = self.resources.naming();
        let (mut views, mut now, mut wanted, mut said) = (Vec::new(), SlotMask::EMPTY, Vec::new(), Telling::default());
        let mut all = [Set0Write { binding: 0, elem: slot, src: Set0Src::null_accel() }; 2 * NULL_WRITES_MAX];
        let mut len = 0;
        let mut add = |write| {
            all[len] = write;
            len += 1;
        };
        for write in writes {
            debug_assert_eq!(write.elem, slot);
            // The two arrays of typed views show one view.
            let same = views.last().copied().filter(|_| matches!(write.src, Set0Src::Texel { .. }));
            let first = said.typed_bytes();
            let shown = match (write.src, same) {
                (Set0Src::Texel { addr, range, format, .. }, Some(view)) if shows_same(writes, addr, range, format) => Some((Set0Src::Texel { view, of: Some((first.buffer, first.offset)), addr, range, format }, first)),
                (src, _) => self.resolved(&naming, slot, src, &mut views, &mut wanted),
            };
            if let Some((src, named)) = shown {
                now |= SlotMask::of_view_binding(write.binding);
                said.add(write.binding, src, named);
                add(Set0Write { src, ..*write });
            }
        }
        let before = self.shown.load(slot as usize);
        self.wanted.forget(&self.resources, slot);
        self.wanted.add(&naming, &self.resources, slot, &wanted);
        self.nulls_over(slot, before.without(now)).for_each(&mut add);
        self.wrote.open(slot);
        apply_classic(&self.device, self.set, &all[..len]);
        drop(naming);
        record_show(&self.shown, &self.wrote, slot, said.words(), now);
        self.views_now(slot, before, views);
    }

    /// Counts the slots that are null for want of a buffer, and need not be any more.
    pub(super) fn count_those_that_came(&self) {
        self.wanted.look(&self.resources);
    }

    pub(super) fn clear(&self, slots: &[u32]) {
        let (mut buffers, mut others, mut showed) = (Vec::with_capacity(slots.len()), Vec::new(), Vec::new());
        for &slot in slots {
            self.wanted.forget(&self.resources, slot);
            let before = begin(&self.shown, &self.wrote, slot);
            if before.without(BESIDE) == BUFFER {
                buffers.push(slot);
            } else if !before.is_empty() {
                others.extend(self.nulls_over(slot, before));
                showed.push((slot, before));
            }
        }
        FREED.add((buffers.len() + showed.len()) as u64);
        self.write_buffers(&buffers, &vec![NULL_BUFFER; buffers.len()]);
        if !others.is_empty() {
            apply_classic(&self.device, self.set, &others);
        }
        record_clear(&self.shown, &self.wrote, slots);
        for (slot, before) in showed {
            self.views_now(slot, before, Vec::new());
        }
    }

    /// `slots`, freed ones that showed buffers alone, are null, but for those that show [`Self::stays`]: they get the mark [`LET_GO`].
    pub(super) fn let_buffers_go(&self, slots: &[u32]) {
        let go: Vec<u32> = slots.iter().copied().filter(|&slot| !mark_let_go(&self.shown, slot)).collect();
        LEFT.add((slots.len() - go.len()) as u64);
        if !go.is_empty() {
            self.clear(&go);
        }
    }

    pub(super) fn sampler(&self, write: &Set0Write) {
        apply_classic(&self.device, self.set, std::slice::from_ref(write));
    }

    /// Writes the storage buffer of each of `slots`, in one call.
    fn write_buffers(&self, slots: &[u32], buffers: &[vk::DescriptorBufferInfo]) {
        let writes: Vec<_> = runs(slots)
            .map(|run| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(BIND_STORAGE_BUFFER)
                    .dst_array_element(slots[run.start])
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&buffers[run])
            })
            .collect();
        if !writes.is_empty() {
            unsafe { self.device.raw.update_descriptor_sets(&writes, &[]) };
        }
    }

    /// Takes a storage buffer from an outbox into `batch`, for [`Self::flush`].
    pub(super) fn from_outbox<'a>(&'a self, batch: &'a RefCell<Batch>) -> impl FnMut(u32, &[u8]) + 'a {
        move |slot, bytes| {
            let (addr, range) = waited(bytes);
            let mut batch = batch.borrow_mut();
            batch.slots.push(slot);
            batch.waiting.push((addr, range));
            let before = begin(&self.shown, &self.wrote, slot);
            debug_assert!(before.intersect(TYPED).is_empty(), "slot {slot} still had a typed view: a pair is cleared before it is free");
            batch.nulls.extend(self.nulls_over(slot, before.without(BUFFER | BESIDE)));
        }
    }

    /// Writes what `batch` took. Behind it a submission sees all of it. The buffers are asked for here, not when they were put into the outbox: one may be gone by now.
    pub(super) fn flush(&self, batch: &RefCell<Batch>) {
        let mut batch = batch.borrow_mut();
        let Batch { slots, waiting, nulls } = &mut *batch;
        {
            let naming = self.resources.naming();
            let named = |(&slot, &(addr, range)): (&u32, &(u64, u64))| {
                Self::named(&naming, slot, addr, range).map_or(NULL_BUFFER, |(buffer, offset)| vk::DescriptorBufferInfo { buffer, offset, range })
            };
            let buffers: Vec<_> = slots.iter().zip(waiting.iter()).map(named).collect();
            // Before the writes, as in `show`: a `Wanted::look` beside this would else say that a slot is null which is not any more. In the writes' order, as a slot may be there twice.
            for ((&slot, shown), &memory) in slots.iter().zip(&buffers).zip(waiting.iter()) {
                self.wanted.forget(&self.resources, slot);
                if shown.buffer == vk::Buffer::null() && memory.0 != 0 {
                    self.wanted.add(&naming, &self.resources, slot, &[memory]);
                }
            }
            self.write_buffers(slots, &buffers);
            if !nulls.is_empty() {
                apply_classic(&self.device, self.set, nulls);
            }
            record_batch(&self.shown, &self.wrote, self.stays, slots.iter().copied().zip(&buffers));
        }
        slots.clear();
        waiting.clear();
        nulls.clear();
    }

    /// Whether `slot` shows a storage buffer alone, not let go, not null, of `range` bytes at `addr`, in a buffer that still lives there. `None`: it is being written, or was while this looked, so nobody can tell.
    pub(super) fn buffer_is(&self, slot: u32, addr: u64, range: u64) -> Option<bool> {
        buffer_matches(&self.shown, &self.wrote, slot, addr, range, |buffer, base, end| self.resources.lives_at(buffer, base, end))
    }

    #[cfg(test)]
    pub(super) fn stays_at(&self, slot: u32) -> bool {
        !self.shown.load(slot as usize).intersect(STAYS).is_empty()
    }

    /// SAFETY: the card no longer reads the set, and nobody writes it any more.
    pub(super) unsafe fn destroy(&self) {
        for view in self.views.lock().unwrap_or_else(|e| e.into_inner()).drain().flat_map(|(_, views)| views) {
            unsafe { self.device.raw.destroy_buffer_view(view, None) };
        }
        unsafe { self.device.raw.destroy_descriptor_pool(self.pool, None) };
    }
}

/// Opens `slot` ahead of its descriptor's write; the marks it had, or none if this sending has opened it already.
#[inline]
pub(super) fn begin(shown: &SlotMasks, wrote: &Wrote, slot: u32) -> SlotMask {
    if wrote.open(slot) { shown.load(slot as usize) } else { SlotMask::EMPTY }
}

/// Stores `words` and `now`, behind `show`'s descriptor write, and closes the slot.
#[inline]
pub(super) fn record_show(shown: &SlotMasks, wrote: &Wrote, slot: u32, words: Words, now: SlotMask) {
    wrote.say(slot, words);
    shown.store(slot as usize, now);
    wrote.close(slot);
}

/// Stores the empty mark, clears `wrote` of slots that showed anything and closes each, behind `clear`'s descriptor writes.
#[inline]
pub(super) fn record_clear(shown: &SlotMasks, wrote: &Wrote, slots: &[u32]) {
    for &slot in slots {
        let before = shown.load(slot as usize);
        if !before.is_empty() {
            shown.store(slot as usize, SlotMask::EMPTY);
            wrote.clear(slot);
        }
        wrote.close(slot);
    }
}

/// Marks a staying slot as let go; returns whether it stays and needs no null write.
#[inline]
fn mark_let_go(shown: &SlotMasks, slot: u32) -> bool {
    let marks = shown.load(slot as usize);
    let stays = marks.without(LET_GO) == STAYING;
    if stays && marks.intersect(LET_GO).is_empty() {
        shown.store(slot as usize, STAYING | LET_GO);
    }
    stays
}

/// Stores what each slot was written with, in the writes' order, behind `flush`'s descriptor writes. All are closed behind the last one: of a slot that is there twice nobody sees the first.
fn record_batch<'a>(shown: &SlotMasks, wrote: &Wrote, stays: vk::Buffer, written: impl Iterator<Item = (u32, &'a vk::DescriptorBufferInfo)> + Clone) {
    written.clone().for_each(|(slot, info)| record_flush(shown, wrote, stays, slot, info));
    written.for_each(|(slot, _)| wrote.close(slot));
}

/// Stores `info` and the slot's mark; [`record_batch`] closes the slot.
#[inline]
fn record_flush(shown: &SlotMasks, wrote: &Wrote, stays_buf: vk::Buffer, slot: u32, info: &vk::DescriptorBufferInfo) {
    let null = info.buffer == vk::Buffer::null();
    let stays = !null && info.buffer == stays_buf;
    wrote.set(slot, Named::of(info));
    shown.store(slot as usize, if null { SlotMask::EMPTY } else if stays { STAYING } else { BUFFER });
}

/// Whether `slot` shows a storage buffer alone, not let go, not null, of `range` bytes at `addr`, in a buffer `lives(buffer, base, end)` confirms lives there; `None` if a write of the slot was on its way or came before `lives` had answered.
fn buffer_matches(shown: &SlotMasks, wrote: &Wrote, slot: u32, addr: u64, range: u64, lives: impl FnOnce(vk::Buffer, u64, u64) -> bool) -> Option<bool> {
    wrote.unchanged(slot, || {
        shown.load(slot as usize).without(STAYS) == BUFFER && holds(wrote.get(slot), addr, range, lives)
    })
}

/// Whether `named` is `range` bytes at `addr`, in a buffer `lives(buffer, base, end)` confirms lives there.
pub(super) fn holds(named: Named, addr: u64, range: u64, lives: impl FnOnce(vk::Buffer, u64, u64) -> bool) -> bool {
    if named.buffer == vk::Buffer::null() || named.bytes != range {
        return false;
    }
    let (Some(base), Some(end)) = (addr.checked_sub(named.offset), named.offset.checked_add(named.bytes)) else {
        return false;
    };
    lives(named.buffer, base, end)
}

/// What `show` tells a slot, gathered write by write.
#[derive(Default)]
pub(super) struct Telling {
    raw: Option<Named>,
    /// The typed view, its address and format; `UNDEFINED` if the two arrays show different ones, which no question asks for.
    typed: Option<(Named, u64, vk::Format)>,
    images: Option<Images>,
}

impl Telling {
    fn typed_bytes(&self) -> Named {
        self.typed.map_or(Named::NULL, |(named, ..)| named)
    }

    pub(super) fn add(&mut self, binding: u32, src: Set0Src, named: Named) {
        match src {
            Set0Src::Buffer { .. } => self.raw = Some(named),
            Set0Src::Texel { addr, range, format, .. } => {
                let this = (Named { bytes: range, ..named }, addr, format);
                self.typed = Some(if self.typed.is_none_or(|other| other == this) { this } else { (this.0, addr, vk::Format::UNDEFINED) });
            }
            Set0Src::Image { view, image_id } => {
                let images = self.images.get_or_insert(Images { image: image_id, ..Images::NONE });
                // The second view is looked for in the first one's image; if either came without a name, nobody can tell.
                images.image = images.image.filter(|_| image_id.is_some());
                *(if binding == BIND_STORAGE_IMAGE { &mut images.storage } else { &mut images.sampled }) = view;
            }
            Set0Src::Accel { .. } | Set0Src::Sampler(_) => {}
        }
    }

    pub(super) fn words(self) -> Words {
        match (self.typed, self.images) {
            (Some((named, _, format)), _) => Words::Typed(named, format),
            (None, Some(images)) => Words::Images(images),
            (None, None) => Words::Buffer(self.raw.unwrap_or(Named::NULL)),
        }
    }
}

/// Whether all typed writes of a slot are of this view.
fn shows_same(writes: &[Set0Write], addr: u64, range: u64, format: vk::Format) -> bool {
    writes.iter().all(|write| match write.src {
        Set0Src::Texel { addr: a, range: r, format: f, .. } => (a, r, f) == (addr, range, format),
        _ => true,
    })
}

#[cfg(test)]
#[path = "plain_tests.rs"]
mod tests;
