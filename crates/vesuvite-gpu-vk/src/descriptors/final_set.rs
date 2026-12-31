//! The final set 0: the views of the new shader interface, one slot number for all arrays.
//!
//! One region of mapped card memory, written by the CPU in place and never read. That is sound because a slot has one writer at a time and is written only while no open list can reach it; its owner (`vesuvite-gpu`'s slots) sees to both. A write ends in a store fence on the writing thread, so whoever learns the slot from it finds the bytes. Nearly all buffers go through [`outbox`] instead, many behind one fence: they are on the card once [`DescriptorManager::send_final_buffers`] returned.
//!
//! A slot shows one view: a write leaves it null in every array it does not name.
//!
//! With `VSV_VK_FINAL_SET=plain` the set is a plain descriptor set instead, behind the same calls ([`plain`]).

use std::cell::RefCell;

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::graphics_heap::{CARD, GraphicsHeap, HELD, ROOM, TitleRange};
use vesuvite_gpu_abi::records_limits::ONLY_RAM;
use vesuvite_gpu_abi::records_layout::{ARRAYS, ArrayKind, BIND_WINDOWS, LayoutArray, RecordsLayout, WINDOW_STEP, WINDOWS};
use vesuvite_gpu_abi::view_record::{DESCRIPTOR_ALIGN, LOOP_REPORT_SLOT, UNMADE_SLOT, start_in_descriptor};
use vesuvite_gpu_abi::{FinalSetInfo, ViewFault, ViewWrite, Writers};

use super::encode::{DESC_BYTES_MAX, DescBytes, DescEncoder, Encoded};
use super::geometry::{SET0_BINDINGS, Set0Geometry, set0_geometry};
use super::layouts::fallback_sampler_desc;
use super::raw::floor_set0_ssbo_range;
use super::*;
use crate::memory::{AllocToken, MemoryManager};

mod outbox;
mod plain;
mod shows;
mod wrote;
use outbox::Outboxes;
use plain::{Batch, PlainSet};

#[cfg(test)]
#[path = "final_set_tests.rs"]
mod tests;

/// The slots below are null for ever.
const NULL_SLOTS: u32 = UNMADE_SLOT + 1;
/// Bytes a uniform window shows.
const WINDOW_LEN: u64 = 64 << 10;

const _: () = assert!(NULL_SLOTS == LOOP_REPORT_SLOT && BIND_WINDOWS as usize == SET0_BINDINGS && ARRAYS == SET0_BINDINGS + 1);

const fn fault(name: &'static str, what: &'static str) -> FaultCounter {
    FaultCounter::new(FaultKind::Fault, "vk.final_set", name).what(what)
}

static REFUSED: FaultCounter = fault("refused", "the final set 0 could not be made, so no shader of the new interface can run");
static NO_WINDOWS: FaultCounter = fault("no_windows", "uniform windows of the final set 0 are null: the graphics heap is not at the title's address");
static BAD_SLOT: FaultCounter = fault("bad_slot", "a write to a slot the final set 0 does not have, or to one that stays null, was dropped");
static OTHER_HEAP: FaultCounter = fault("other_heap", "a view or sampler was written into a heap that is not the final set's: it is dropped, as no other set exists");

fn note(counter: &'static FaultCounter, detail: std::fmt::Arguments<'_>) {
    let count = counter.hit();
    if should_warn_pow2(count) {
        tracing::error!(target: "vesuvite_gpu_vk::descriptors", count, fault = counter.name(), "final set 0: {detail}");
    }
}

/// Empties this core's write-combining buffers, so the bytes are out before anyone can learn the slot.
#[inline]
fn store_fence() {
    // SAFETY: `sse` is part of every x86_64 target, and `sfence` only orders stores.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_sfence()
    };
    #[cfg(not(target_arch = "x86_64"))]
    std::sync::atomic::fence(Ordering::SeqCst);
}

/// What a device offers one set of `slots` views.
#[derive(Clone, Copy, Debug)]
struct Offer {
    views: u32,
    samplers: u32,
    /// `None` without ray queries, where the set needs none.
    structures: Option<u32>,
    windows: u32,
    window_len: u64,
    window_align: u64,
    storage_align: u64,
    resources: u32,
    null_descriptor: bool,
}

impl Offer {
    fn of(device: &VkDevice) -> Self {
        let inst = &device.instance;
        let limits = unsafe { inst.instance.get_physical_device_properties(inst.physical_device) }.limits;
        let offer = Self::in_buffer(device, &limits);
        if !device.plain_final_set {
            return offer;
        }
        // A layout with update after bind has limits of its own.
        let mut after_bind = vk::PhysicalDeviceDescriptorIndexingProperties::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut after_bind);
        unsafe { inst.instance.get_physical_device_properties2(inst.physical_device, &mut props) };
        let p = after_bind;
        // Two arrays each count as sampled and as storage images.
        let sampled = p.max_per_stage_descriptor_update_after_bind_sampled_images.min(p.max_descriptor_set_update_after_bind_sampled_images) / 2;
        let storage = p.max_per_stage_descriptor_update_after_bind_storage_images.min(p.max_descriptor_set_update_after_bind_storage_images) / 2;
        let buffers = p.max_per_stage_descriptor_update_after_bind_storage_buffers.min(p.max_descriptor_set_update_after_bind_storage_buffers);
        Self {
            views: sampled.min(storage).min(buffers),
            samplers: p.max_per_stage_descriptor_update_after_bind_samplers.min(p.max_descriptor_set_update_after_bind_samplers),
            windows: p.max_per_stage_descriptor_update_after_bind_uniform_buffers.min(p.max_descriptor_set_update_after_bind_uniform_buffers),
            resources: p.max_per_stage_update_after_bind_resources,
            ..offer
        }
    }

    fn in_buffer(device: &VkDevice, limits: &vk::PhysicalDeviceLimits) -> Self {
        Self {
            views: device.caps.view_heap_limit,
            samplers: device.max_sampler_descriptors,
            structures: device.has_ray_query.then_some(device.max_accel_descriptors),
            windows: limits.max_per_stage_descriptor_uniform_buffers.min(limits.max_descriptor_set_uniform_buffers),
            window_len: u64::from(limits.max_uniform_buffer_range),
            window_align: limits.min_uniform_buffer_offset_alignment,
            storage_align: device.min_storage_buffer_offset_alignment,
            resources: limits.max_per_stage_resources,
            null_descriptor: device.has_robustness2,
        }
    }

    /// The first thing that is less than a set of `slots` views needs.
    fn short_of(&self, slots: u32) -> Option<String> {
        let arrays = if self.structures.is_some() { 6 } else { 5 };
        let resources = u64::from(slots) * arrays + u64::from(MAX_SAMPLER_SLOTS + WINDOWS);
        let least = [
            ("views in every array", u64::from(self.views), u64::from(slots)),
            ("ray structures", u64::from(self.structures.unwrap_or(slots)), u64::from(slots)),
            ("samplers", u64::from(self.samplers), u64::from(MAX_SAMPLER_SLOTS)),
            ("uniform buffers", u64::from(self.windows), u64::from(WINDOWS)),
            ("bytes in a uniform buffer", self.window_len, WINDOW_LEN),
            ("resources in a stage", u64::from(self.resources), resources),
        ];
        if let Some((what, has, needs)) = least.into_iter().find(|&(_, has, needs)| has < needs) {
            return Some(format!("the device offers {has} {what}, the set needs {needs}"));
        }
        let grids = [("storage", self.storage_align, DESCRIPTOR_ALIGN), ("uniform", self.window_align, WINDOW_STEP)];
        if let Some((what, has, needs)) = grids.into_iter().find(|&(_, has, needs)| !needs.is_multiple_of(has.max(1))) {
            return Some(format!("{what} buffers start on {has} bytes here, the set's on {needs}"));
        }
        (!self.null_descriptor).then(|| "the device has no null descriptors".into())
    }
}

/// What uniform window `i` shows: up to 64 KiB, cut at the end of the buffer it starts in (at the card address of the window). `None` where the heap is neither at the title's address nor relocated contiguously below 4 GiB.
fn window(i: u32, heap: Option<GraphicsHeap>) -> Option<TitleRange> {
    let heap = heap?;
    let title = ROOM.at + u64::from(i) * WINDOW_STEP;
    let part = if HELD.holds(title, 1) { heap.held.then_some(HELD) } else { (heap.at_title_address() || heap.usable_for_records()).then_some(CARD) }?;
    let at = heap.card_of_room(title).unwrap_or(title);
    Some(TitleRange { at, len: WINDOW_LEN.min(part.end() - title) })
}

/// The storage buffer that shows `len` bytes at `at`; `None` is the null view.
fn storage_at(at: u64, len: u64, max_storage_range: u64) -> Option<Set0Src> {
    if at == 0 || len == 0 {
        return None;
    }
    let start = u64::from(start_in_descriptor(at));
    let range = floor_set0_ssbo_range(len.saturating_add(start), u64::MAX, 0, max_storage_range)?;
    Some(Set0Src::Buffer { buffer: vk::Buffer::null(), offset: 0, range, avail: range, addr: at - start })
}

/// The arrays of views and samplers in the region, and which of them each slot may show something in.
struct SlotArrays {
    region: *mut u8,
    geom: Set0Geometry,
    /// The null of every view array.
    nulls: [Option<DescBytes>; SET0_BINDINGS],
    shown: SlotMasks,
}

// SAFETY: `region` is host memory that outlives this; a slot's bytes have one writer at a time (module text), and nobody reads them on the CPU.
unsafe impl Send for SlotArrays {}
unsafe impl Sync for SlotArrays {}

impl SlotArrays {
    /// SAFETY: `region` points to the writable bytes of a set laid out as `geom`, which outlive this.
    unsafe fn new(region: *mut u8, geom: Set0Geometry, slots: u32) -> Self {
        Self { region, geom, nulls: [None; SET0_BINDINGS], shown: SlotMasks::new(slots as usize) }
    }

    fn put(&self, binding: u32, elem: u32, bytes: &[u8]) {
        let at = self.geom.slot_range(binding, elem, 1).unwrap_or_else(|| panic!("final set 0 has no element {elem} of binding {binding}"));
        assert_eq!(at.len(), bytes.len(), "final set 0: descriptor size of binding {binding}");
        // SAFETY: the geometry keeps the range inside the region; the slot is this thread's.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.region.add(at.start), bytes.len()) };
    }

    /// Before the set is shared: `bytes` in every element of `binding`, kept as its null if it is a view array.
    fn fill(&mut self, binding: u32, bytes: &DescBytes) {
        const ROW: u32 = 4096;
        let count = self.geom.count[binding as usize];
        let row = bytes.as_slice().repeat(ROW.min(count) as usize);
        for first in (0..count).step_by(ROW as usize) {
            let at = self.geom.slot_range(binding, first, ROW.min(count - first)).expect("inside the array");
            // SAFETY: as in `put`; nobody else knows the region yet.
            unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), self.region.add(at.start), at.len()) };
        }
        if binding != BIND_SAMPLER_HEAP {
            self.nulls[binding as usize] = Some(*bytes);
        }
    }

    /// `slot` shows `writes`, and null in every other array.
    fn show(&self, slot: u32, writes: impl IntoIterator<Item = Encoded>) {
        let mut now = SlotMask::EMPTY;
        for w in writes {
            debug_assert_eq!(w.elem, slot);
            self.put(w.binding, slot, w.bytes.as_slice());
            now |= SlotMask::of_view_binding(w.binding);
        }
        self.only(slot, now);
        store_fence();
    }

    /// Stores a storage buffer from an outbox, whose sender has the fence.
    fn from_outbox(&self) -> impl FnMut(u32, &[u8]) + '_ {
        |slot, bytes| {
            self.put(BIND_STORAGE_BUFFER, slot, bytes);
            self.only(slot, SlotMask::of_view_binding(BIND_STORAGE_BUFFER));
        }
    }

    /// One fence for all of `slots`.
    fn clear(&self, slots: &[u32]) {
        slots.iter().for_each(|&slot| self.only(slot, SlotMask::EMPTY));
        store_fence();
    }

    fn sampler(&self, w: &Encoded) {
        self.put(BIND_SAMPLER_HEAP, w.elem, w.bytes.as_slice());
        store_fence();
    }

    /// Whether `slot` shows `w` and nothing else; `None` if the arrays do not lie on whole words. Reads the region.
    fn is(&self, slot: u32, w: &Encoded) -> Option<bool> {
        let at = self.geom.slot_range(w.binding, slot, 1).filter(|at| at.len().is_multiple_of(8) && at.start.is_multiple_of(8))?;
        // Whole words: each read is a trip to the card.
        let words = w.bytes.as_slice().chunks_exact(8).zip(at.step_by(8));
        // SAFETY: the geometry keeps the range inside the region, which is on 8 bytes; a writer beside this gives a mix, which is no right answer either.
        let right = words.map(|(word, at)| unsafe { self.region.add(at).cast::<u64>().read_volatile() }.to_ne_bytes() == *word).all(|same| same);
        Some(self.shown.load(slot as usize) == SlotMask::of_view_binding(w.binding) && right)
    }

    /// Nulls what `slot` showed outside `now`.
    fn only(&self, slot: u32, now: SlotMask) {
        let stale = self.shown.load(slot as usize).without(now);
        for (binding, null) in (0u32..).zip(&self.nulls) {
            if !stale.intersect(SlotMask::of_view_binding(binding)).is_empty() {
                self.put(binding, slot, null.as_ref().expect("every view array was filled").as_slice());
            }
        }
        self.shown.store(slot as usize, now);
    }
}

/// The set in a descriptor buffer.
struct InBuffer {
    arrays: SlotArrays,
    encoder: DescEncoder,
    buffer: vk::Buffer,
    token: AllocToken,
    address: u64,
    bytes: u64,
    memory: Arc<MemoryManager>,
}

impl InBuffer {
    /// A write as the buffer has it.
    fn encoded(&self, device: &VkDevice, w: &Set0Write) -> Encoded {
        Encoded { binding: w.binding, elem: w.elem, bytes: self.encoder.encode(device, w) }
    }
}

enum Storage {
    InBuffer(InBuffer),
    Plain(PlainSet),
}

pub(super) struct FinalSet {
    heap: DescHeapHandle,
    slots: u32,
    storage: Storage,
    outboxes: Arc<Outboxes>,
    layout: vk::DescriptorSetLayout,
}

impl FinalSet {
    /// SAFETY: the card no longer reads the set, and nobody writes it any more.
    pub(super) unsafe fn destroy(&self, device: &VkDevice) {
        match &self.storage {
            Storage::InBuffer(own) => {
                device.va_tombs.record(crate::diag::Tombstone {
                    kind: crate::diag::VaKind::DescriptorBuffer,
                    handle: own.buffer.as_raw(),
                    va_start: own.address,
                    va_end: own.address + own.bytes,
                    label: "final_set0",
                    destroyed_at_submit_seq: device.diag.last_submit_seq(),
                });
                let (sampler_hits, sampler_misses, view_hits, view_misses) = own.encoder.cache_stats();
                tracing::info!(target: "vesuvite_gpu_vk::descriptors", sampler_hits, sampler_misses, view_hits, view_misses, "final set 0 goes: lookups of encoded descriptors");
                unsafe { device.raw.destroy_buffer(own.buffer, None) };
                own.memory.free(own.token);
            }
            Storage::Plain(set) => unsafe { set.destroy() },
        }
        unsafe { device.raw.destroy_descriptor_set_layout(self.layout, None) };
    }

    pub(super) fn slots(&self) -> u32 {
        self.slots
    }

    /// Whether `slot` can show a view.
    fn takes(&self, slot: u32) -> bool {
        (NULL_SLOTS..self.slots).contains(&slot)
    }

    pub(super) fn binding(&self) -> Option<DescBufferBinding> {
        match &self.storage {
            Storage::InBuffer(own) => Some(DescBufferBinding { address: own.address, usage: crate::memory::DESCRIPTOR_BUFFER_USAGE }),
            Storage::Plain(_) => None,
        }
    }

    pub(super) fn plain_set(&self) -> Option<vk::DescriptorSet> {
        match &self.storage {
            Storage::InBuffer(_) => None,
            Storage::Plain(set) => Some(set.set),
        }
    }

    pub(super) fn live_hit(&self, va: u64) -> Option<crate::diag::LiveHit> {
        // A plain set has no address of its own to be hit.
        let Storage::InBuffer(own) = &self.storage else { return None };
        (own.address..own.address + own.bytes).contains(&va).then(|| crate::diag::LiveHit {
            kind: crate::diag::VaKind::DescriptorBuffer,
            handle: own.buffer.as_raw(),
            base: own.address,
            size: own.bytes,
            label: "final_set0",
        })
    }

    /// `slot` shows `writes`, and null in every other array.
    fn show(&self, device: &VkDevice, slot: u32, writes: &[Set0Write]) {
        match &self.storage {
            Storage::InBuffer(own) => own.arrays.show(slot, writes.iter().map(|w| own.encoded(device, w))),
            Storage::Plain(set) => set.show(slot, writes),
        }
    }

    fn clear(&self, slots: &[u32]) {
        match &self.storage {
            Storage::InBuffer(own) => own.arrays.clear(slots),
            Storage::Plain(set) => set.clear(slots),
        }
    }

    /// Runs `send` with what writes a descriptor of an outbox, and with what puts all of them on the card.
    fn sending<R>(&self, send: impl FnOnce(&mut dyn FnMut(u32, &[u8]), &dyn Fn()) -> R) -> R {
        match &self.storage {
            Storage::InBuffer(own) => send(&mut own.arrays.from_outbox(), &store_fence),
            Storage::Plain(set) => {
                let batch = RefCell::new(Batch::default());
                let sent = send(&mut set.from_outbox(&batch), &|| set.flush(&batch));
                sent
            }
        }
    }
}

/// The descriptor of `array`, and how many of it the set has.
fn descriptors_of(array: &LayoutArray, ray_query: bool) -> (vk::DescriptorType, u32) {
    match array.kind {
        // Its place in the set, which nothing reads.
        ArrayKind::Structures if !ray_query => (vk::DescriptorType::STORAGE_BUFFER, 1),
        kind => (vk::DescriptorType::from_raw(kind as i32), array.count),
    }
}

/// Descriptors in each array of a set of `slots` views, but for the windows.
fn array_counts(device: &VkDevice, slots: u32) -> [u32; SET0_BINDINGS] {
    let arrays = RecordsLayout::of(slots, device.plain_final_set).arrays;
    std::array::from_fn(|binding| descriptors_of(&arrays[binding], device.has_ray_query).1)
}

/// Why `device` cannot have a set of `slots` views, for all that is known without making it. A preparation asks it for the game to come.
pub(super) fn short_of(device: &VkDevice, slots: u32) -> Option<String> {
    if device.plain_final_set {
        // The driver places a plain set; it takes no descriptor buffer and no mapped memory of ours.
        return Offer::of(device).short_of(slots);
    }
    let Some(caps) = device.desc_buffer.as_ref() else {
        return Some("it needs a descriptor buffer, which this device does not use".into());
    };
    if let Some(short) = Offer::of(device).short_of(slots) {
        return Some(short);
    }
    let range = caps.max_resource_range.min(caps.max_sampler_range);
    match layout_bytes(device, slots) {
        Err(e) => Some(e.to_string()),
        Ok(bytes) if bytes > range => Some(format!("{bytes} bytes of descriptors, the device takes {range} in a set")),
        Ok(_) => (!crate::memory::maps_card_memory(device)).then(|| "the CPU cannot write all of the card's memory in place (Resizable BAR is off)".into()),
    }
}

/// Where the CPU writes a set that got its memory; else why there is none.
fn region_of(mapped: Option<*mut u8>, on_card: bool) -> Result<*mut u8, &'static str> {
    match mapped {
        None => Err("the CPU cannot write its memory"),
        Some(_) if !on_card => Err(ONLY_RAM),
        Some(region) => Ok(region),
    }
}

/// Bytes of the descriptors of a set of `slots` views, which the device's own sizes give.
fn layout_bytes(device: &VkDevice, slots: u32) -> BackendResult<u64> {
    let caps = device.desc_buffer.as_ref().ok_or_else(|| BackendError::Unsupported("no descriptor buffers".into()))?;
    let layout = build_layout(device, slots)?;
    // SAFETY: a layout of this device's, which nothing else names.
    unsafe {
        let bytes = caps.ext.get_descriptor_set_layout_size(layout);
        device.raw.destroy_descriptor_set_layout(layout, None);
        Ok(bytes)
    }
}

/// Bytes of mapped card memory to take at start for a set of `slots` views; 0 for a plain set, and where the device cannot have one, which [`DescriptorManager::create_final_set`] says.
pub(crate) fn block(device: &VkDevice, slots: u32) -> BackendResult<u64> {
    if device.plain_final_set || short_of(device, slots).is_some() {
        return Ok(0);
    }
    Ok(layout_bytes(device, slots)?.next_multiple_of(1 << 20))
}

/// Every binding of set 0, and its flags.
pub(super) fn layout_bindings(layout: &RecordsLayout, ray_query: bool) -> ([vk::DescriptorSetLayoutBinding<'static>; ARRAYS], [vk::DescriptorBindingFlags; ARRAYS]) {
    let bindings = layout.arrays.map(|array| {
        let (ty, count) = descriptors_of(&array, ray_query);
        vk::DescriptorSetLayoutBinding::default().binding(array.binding).descriptor_type(ty).descriptor_count(count).stage_flags(vk::ShaderStageFlags::from_raw(layout.stages))
    });
    (bindings, layout.arrays.map(|array| vk::DescriptorBindingFlags::from_raw(layout.flags_of(array.kind))))
}

/// The layout of set 0 with `slots` views in an array, made of nothing but [`RecordsLayout`].
pub(super) fn build_layout(device: &VkDevice, slots: u32) -> BackendResult<vk::DescriptorSetLayout> {
    let layout = RecordsLayout::of(slots, device.plain_final_set);
    let (bindings, flags) = layout_bindings(&layout, device.has_ray_query);
    let mut flags_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
    let info = vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::from_raw(layout.set_flags)).bindings(&bindings).push_next(&mut flags_info);
    unsafe { device.raw.create_descriptor_set_layout(&info, None) }.map_err(|e| vk_err("create the final set 0 layout", e))
}

impl DescriptorManager {
    /// [`HostBackend::create_final_set`](vesuvite_gpu_abi::HostBackend::create_final_set).
    pub fn create_final_set(&self, memory: &Arc<MemoryManager>, slots: u32) -> BackendResult<FinalSetInfo> {
        for counter in [&REFUSED, &NO_WINDOWS, &BAD_SLOT, &OTHER_HEAP] {
            counter.register();
        }
        self.make_final_set(memory, slots).inspect_err(|e| note(&REFUSED, format_args!("not made: {e}")))
    }

    fn make_final_set(&self, memory: &Arc<MemoryManager>, slots: u32) -> BackendResult<FinalSetInfo> {
        let device = &self.device;
        if self.final_set.get().is_some() || slots <= NULL_SLOTS {
            return Err(BackendError::InvalidArgument(format!("asked for {slots} slots, or for a second set")));
        }
        if let Some(short) = short_of(device, slots) {
            return Err(BackendError::Unsupported(short));
        }
        let layout = build_layout(device, slots)?;
        let made = if device.plain_final_set { self.plain_final_set(memory, slots, layout) } else { self.fill_final_set(memory, slots, layout) };
        let set = made.inspect_err(|_| unsafe { device.raw.destroy_descriptor_set_layout(layout, None) })?;
        let info = FinalSetInfo { heap: set.heap, slots, nulls_freed: device.plain_final_set };
        if let Err(second) = self.final_set.set(set) {
            // SAFETY: nobody learned of it.
            unsafe { second.destroy(device) };
            return Err(BackendError::InvalidArgument("asked for a second set".into()));
        }
        Ok(info)
    }

    /// The set as a plain one. Its caller destroys `layout` on an error.
    fn plain_final_set(&self, memory: &Arc<MemoryManager>, slots: u32, layout: vk::DescriptorSetLayout) -> BackendResult<FinalSet> {
        let fallback = self.get_or_create_sampler(&fallback_sampler_desc())?;
        let set = PlainSet::new(&self.device, &self.resources, layout, slots, self.final_null_writes(false, slots), fallback, memory.graphics_heap())?;
        tracing::info!(target: "vesuvite_gpu_vk::descriptors", slots, windows = WINDOWS, "final set 0 made, a plain descriptor set");
        let heap = DescHeapHandle::from_parts(self.next_heap_id.fetch_add(1, Ordering::Relaxed), 1);
        Ok(FinalSet { heap, slots, storage: Storage::Plain(set), outboxes: Outboxes::new(plain::WAITING), layout })
    }

    /// The set in a descriptor buffer on the card. Its caller destroys `layout` on an error.
    fn fill_final_set(
        &self,
        memory: &Arc<MemoryManager>,
        slots: u32,
        layout: vk::DescriptorSetLayout,
    ) -> BackendResult<FinalSet> {
        let device = &self.device;
        let Some(caps) = device.desc_buffer.as_ref() else {
            return Err(BackendError::Unsupported("it needs a descriptor buffer, which this device does not use".into()));
        };
        let bytes = unsafe { caps.ext.get_descriptor_set_layout_size(layout) };
        let offset = |binding: u32| unsafe { caps.ext.get_descriptor_set_layout_binding_offset(layout, binding) };
        let offsets: [u64; SET0_BINDINGS] = std::array::from_fn(|b| offset(b as u32));
        let counts = array_counts(device, slots);
        let geom = set0_geometry(&caps.sizes, device.has_ray_query, offsets, counts, bytes);
        let encoder = DescEncoder::new(&geom, device.has_robustness2, device.has_ray_query)?;
        let window_size = caps.sizes.uniform_buffer;
        let windows_at = offset(BIND_WINDOWS);
        if window_size == 0 || window_size > DESC_BYTES_MAX || windows_at + u64::from(WINDOWS) * window_size as u64 > bytes {
            return Err(BackendError::Unsupported(format!("uniform descriptors of {window_size} bytes at {windows_at} of {bytes}")));
        }
        let space = caps.resource_space.min(caps.sampler_space).min(caps.combined_space);
        if bytes > space {
            return Err(BackendError::Unsupported(format!("{bytes} bytes of descriptors, the device takes {space} in all")));
        }
        let fallback = self.get_or_create_sampler(&fallback_sampler_desc())?;
        let made = memory.descriptor_buffer(bytes)?;
        let region = match region_of(made.token.mapped, made.on_card) {
            Ok(region) => region,
            Err(why) => {
                // SAFETY: nothing names the buffer yet.
                unsafe { device.raw.destroy_buffer(made.buffer, None) };
                memory.free(made.token);
                return Err(BackendError::Unsupported(format!("{bytes} bytes: {why}")));
            }
        };
        // SAFETY: `made` has `bytes` mapped bytes, and `FinalSet` keeps it as long as the arrays.
        let mut arrays = unsafe { SlotArrays::new(region, geom, slots) };
        let (nulls, len) = self.final_null_writes(true, slots);
        let sampler = Set0Write { binding: BIND_SAMPLER_HEAP, elem: 0, src: Set0Src::Sampler(fallback) };
        for w in nulls[..len].iter().chain([&sampler]) {
            arrays.fill(w.binding, &encoder.encode(device, w));
        }
        let heap = memory.graphics_heap();
        for i in 0..WINDOWS {
            let shown = window(i, heap);
            let address = vk::DescriptorAddressInfoEXT::default().address(shown.map_or(0, |w| w.at)).range(shown.map_or(vk::WHOLE_SIZE, |w| w.len));
            let data = vk::DescriptorDataEXT { p_uniform_buffer: &address };
            let mut out = [0u8; DESC_BYTES_MAX];
            // SAFETY: the window's range lies in one buffer of the heap; the descriptor's place was checked against `bytes`.
            unsafe {
                caps.ext.get_descriptor(&vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::UNIFORM_BUFFER).data(data), &mut out[..window_size]);
                std::ptr::copy_nonoverlapping(out.as_ptr(), region.add(windows_at as usize + i as usize * window_size), window_size);
            }
        }
        store_fence();

        let dark = (0..WINDOWS).filter(|&i| window(i, heap).is_none()).count();
        tracing::info!(
            target: "vesuvite_gpu_vk::descriptors",
            slots,
            card_offers = device.caps.view_heap_limit,
            bytes,
            address = format_args!("{:#x}", made.address),
            windows = WINDOWS as usize - dark,
            "final set 0 made, in a descriptor buffer"
        );
        if dark != 0 {
            note(&NO_WINDOWS, format_args!("{dark} of {WINDOWS} uniform windows are null: {heap:x?}"));
        }
        let heap = DescHeapHandle::from_parts(self.next_heap_id.fetch_add(1, Ordering::Relaxed), 1);
        let own = InBuffer { arrays, encoder, buffer: made.buffer, token: made.token, address: made.address, bytes, memory: Arc::clone(memory) };
        let outboxes = Outboxes::new(geom.desc_size[BIND_STORAGE_BUFFER as usize] as usize);
        Ok(FinalSet { heap, slots, storage: Storage::InBuffer(own), outboxes, layout })
    }

    /// [`HostBackend::write_final_buffer`](vesuvite_gpu_abi::HostBackend::write_final_buffer).
    pub fn write_final_buffer(&self, slot: u32, at: u64, len: u64) -> ViewWrite {
        self.final_buffer(slot, at, len, |set, src| set.show(&self.device, slot, &[Set0Write { binding: BIND_STORAGE_BUFFER, elem: slot, src }]))
    }

    /// [`HostBackend::write_final_buffer_later`](vesuvite_gpu_abi::HostBackend::write_final_buffer_later).
    pub fn write_final_buffer_later(&self, slot: u32, at: u64, len: u64) -> ViewWrite {
        self.final_buffer(slot, at, len, |set, src| {
            let encode = |out: &mut [u8]| match (&set.storage, src) {
                (Storage::Plain(_), Set0Src::Buffer { addr, range, .. }) => plain::wait(addr, range, out),
                (Storage::Plain(_), other) => unreachable!("a buffer's view is {other:?}"),
                (Storage::InBuffer(own), _) => own.encoder.encode_storage_buffer(&self.device, &src, out),
            };
            if !set.sending(|write, fence| set.outboxes.put(slot, encode, write, fence)) {
                set.show(&self.device, slot, &[Set0Write { binding: BIND_STORAGE_BUFFER, elem: slot, src }]);
            }
        })
    }

    /// [`HostBackend::send_final_buffers`](vesuvite_gpu_abi::HostBackend::send_final_buffers).
    pub fn send_final_buffers(&self, of: Writers) -> u32 {
        self.final_set.get().map_or(0, |set| {
            let sent = set.sending(|write, fence| match of {
                Writers::Caller => set.outboxes.send_own(write, fence),
                Writers::All => set.outboxes.send_all(write, fence),
            });
            // Once a submission.
            if let (Writers::All, Storage::Plain(plain)) = (of, &set.storage) {
                plain.count_those_that_came();
            }
            sent
        })
    }

    fn final_buffer(&self, slot: u32, at: u64, len: u64, show: impl FnOnce(&FinalSet, Set0Src)) -> ViewWrite {
        let Some(set) = self.final_set.get() else {
            note(&BAD_SLOT, format_args!("buffer at slot {slot}, and there is no set"));
            return ViewWrite::Failed(ViewFault::SlotOutOfRange);
        };
        if !set.takes(slot) {
            note(&BAD_SLOT, format_args!("buffer at slot {slot} of {}", set.slots));
            return ViewWrite::Failed(ViewFault::SlotOutOfRange);
        }
        let Some(src) = storage_at(at, len, self.device.max_storage_buffer_range) else {
            set.clear(&[slot]);
            return ViewWrite::Null;
        };
        show(set, src);
        ViewWrite::Written
    }

    /// [`HostBackend::final_buffer_is`](vesuvite_gpu_abi::HostBackend::final_buffer_is). A buffer still waiting in an outbox is not in the set yet: ask behind a sending ([`Self::send_final_buffers`]).
    pub fn final_buffer_is(&self, slot: u32, at: u64, len: u64) -> Option<bool> {
        let set = self.final_set.get()?;
        let Some(src) = storage_at(at, len, self.device.max_storage_buffer_range).filter(|_| set.takes(slot)) else {
            return Some(false);
        };
        match &set.storage {
            Storage::InBuffer(own) => own.arrays.is(slot, &own.encoded(&self.device, &Set0Write { binding: BIND_STORAGE_BUFFER, elem: slot, src })),
            Storage::Plain(set) => {
                let Set0Src::Buffer { addr, range, .. } = src else { unreachable!("storage_at returns a buffer") };
                set.buffer_is(slot, addr, range)
            }
        }
    }

    /// [`HostBackend::clear_final_slots`](vesuvite_gpu_abi::HostBackend::clear_final_slots).
    pub fn clear_final_slots(&self, slots: &[u32]) {
        match self.final_set.get().filter(|set| slots.iter().all(|&slot| slot < set.slots)) {
            Some(set) => set.clear(slots),
            None => note(&BAD_SLOT, format_args!("clear of slots {slots:?}")),
        }
    }

    /// [`HostBackend::let_final_buffers_go`](vesuvite_gpu_abi::HostBackend::let_final_buffers_go).
    pub fn let_final_buffers_go(&self, slots: &[u32]) {
        match self.final_set.get().filter(|set| slots.iter().all(|&slot| slot < set.slots)) {
            Some(FinalSet { storage: Storage::Plain(set), .. }) => set.let_buffers_go(slots),
            _ => self.clear_final_slots(slots),
        }
    }

    /// Slots counted as null though a buffer has come that holds their memory.
    #[cfg(test)]
    pub(crate) fn test_came_later() -> u64 {
        plain::CAME.get()
    }

    /// Whether final `slot` has the mark of a buffer that stays for the run; never in a descriptor buffer.
    #[cfg(test)]
    pub(crate) fn test_stays(&self, slot: u32) -> bool {
        matches!(self.final_set.get(), Some(FinalSet { storage: Storage::Plain(set), .. }) if set.stays_at(slot))
    }

    pub(super) fn final_set_of(&self, heap: DescHeapHandle) -> Option<&FinalSet> {
        self.final_set.get().filter(|set| set.heap == heap)
    }

    /// Whether there is a final set 0 whose addresses nobody but the driver knows ([`FinalSet::live_hit`]).
    pub(crate) fn final_set_is_plain(&self) -> bool {
        self.final_set.get().is_some_and(|set| matches!(set.storage, Storage::Plain(_)))
    }

    /// The final set if `heap` is its own; any other heap has no descriptors behind it, and a write to it is a fault.
    fn final_set_written(&self, heap: DescHeapHandle, slot: u32) -> Option<&FinalSet> {
        let set = self.final_set_of(heap);
        if set.is_none() {
            note(&OTHER_HEAP, format_args!("write to slot {slot} of {heap:?}, which is not the final set"));
        }
        set
    }

    /// `slot` shows `writes` and nothing else; of samplers, each its own slot.
    pub(super) fn final_set_shows(&self, heap: DescHeapHandle, slot: u32, writes: &[Set0Write]) -> ViewWrite {
        let Some(set) = self.final_set_written(heap, slot) else {
            return ViewWrite::Failed(ViewFault::SlotOutOfRange);
        };
        let samplers = writes.iter().any(|w| w.binding == BIND_SAMPLER_HEAP);
        let takes = if samplers { slot < MAX_SAMPLER_SLOTS } else { set.takes(slot) };
        if !takes {
            note(&BAD_SLOT, format_args!("{writes:?} at slot {slot} of {}", set.slots));
            return ViewWrite::Failed(ViewFault::SlotOutOfRange);
        }
        match &set.storage {
            _ if !samplers => set.show(&self.device, slot, writes),
            Storage::InBuffer(own) => writes.iter().for_each(|w| own.arrays.sampler(&own.encoded(&self.device, w))),
            Storage::Plain(set) => writes.iter().for_each(|w| set.sampler(w)),
        }
        ViewWrite::Written
    }

    /// `slot` is null in every array.
    pub(super) fn final_set_clears(&self, heap: DescHeapHandle, slot: u32) -> ViewWrite {
        let Some(set) = self.final_set_written(heap, slot) else {
            return ViewWrite::Failed(ViewFault::SlotOutOfRange);
        };
        if slot >= set.slots {
            note(&BAD_SLOT, format_args!("clear of slot {slot} of {}", set.slots));
            return ViewWrite::Failed(ViewFault::SlotOutOfRange);
        }
        set.clear(&[slot]);
        ViewWrite::Null
    }
}
