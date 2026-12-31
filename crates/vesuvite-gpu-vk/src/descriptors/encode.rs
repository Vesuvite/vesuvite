//! Views and samplers as the bytes a descriptor buffer holds.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{PoisonError, RwLock};

use ash::vk;
use vesuvite_gpu_abi::{BackendError, BackendResult, ImageId};

use super::geometry::{SET0_BINDINGS, Set0Geometry, set0_descriptor_type};
use super::raw::{Set0Src, Set0Write};
use crate::device::VkDevice;

pub(super) const DESC_BYTES_MAX: usize = 256;

fn image_info(view: vk::ImageView, null_desc: bool) -> vk::DescriptorImageInfo {
    debug_assert!(
        view != vk::ImageView::null() || null_desc,
        "null image view without nullDescriptor"
    );
    vk::DescriptorImageInfo::default()
        .image_view(view)
        .image_layout(vk::ImageLayout::GENERAL)
}

fn address_info(
    addr: u64,
    range: u64,
    format: vk::Format,
    null_desc: bool,
) -> vk::DescriptorAddressInfoEXT<'static> {
    if addr == 0 {
        debug_assert!(
            null_desc,
            "zero descriptor address without nullDescriptor (08938)"
        );
        return vk::DescriptorAddressInfoEXT::default()
            .range(vk::WHOLE_SIZE)
            .format(format);
    }
    debug_assert!(
        range != vk::WHOLE_SIZE,
        "WHOLE_SIZE with a non-zero address (08939)"
    );
    vk::DescriptorAddressInfoEXT::default()
        .address(addr)
        .range(range)
        .format(format)
}

// What one set0 descriptor is built from, before VkDescriptorGetInfoEXT borrows it.
#[derive(Clone, Copy, Debug)]
pub(super) enum DescPayload {
    SampledImage(vk::DescriptorImageInfo),
    StorageImage(vk::DescriptorImageInfo),
    Sampler(vk::Sampler),
    StorageBuffer(vk::DescriptorAddressInfoEXT<'static>),
    UniformTexel(vk::DescriptorAddressInfoEXT<'static>),
    StorageTexel(vk::DescriptorAddressInfoEXT<'static>),
    Accel(vk::DeviceAddress),
}

pub(super) fn descriptor_payload(
    ty: vk::DescriptorType,
    src: &Set0Src,
    null_desc: bool,
    ssbo_align: u64,
) -> DescPayload {
    use vk::DescriptorType as T;
    match (ty, *src) {
        (T::SAMPLED_IMAGE, Set0Src::Image { view, .. }) => {
            DescPayload::SampledImage(image_info(view, null_desc))
        }
        (T::STORAGE_IMAGE, Set0Src::Image { view, .. }) => {
            DescPayload::StorageImage(image_info(view, null_desc))
        }
        (T::SAMPLER, Set0Src::Sampler(s)) => {
            debug_assert!(s != vk::Sampler::null(), "null sampler descriptor");
            DescPayload::Sampler(s)
        }
        (
            T::STORAGE_BUFFER,
            Set0Src::Buffer {
                addr, range, avail, ..
            },
        ) => {
            debug_assert!(
                addr.is_multiple_of(ssbo_align.max(1)),
                "SSBO descriptor address 0x{addr:x} not aligned to {ssbo_align} (12266)"
            );
            let range = if range == vk::WHOLE_SIZE {
                avail
            } else {
                range
            };
            DescPayload::StorageBuffer(address_info(addr, range, vk::Format::UNDEFINED, null_desc))
        }
        (
            T::UNIFORM_TEXEL_BUFFER | T::STORAGE_TEXEL_BUFFER,
            Set0Src::Texel {
                addr,
                range,
                format,
                ..
            },
        ) => {
            debug_assert!(
                format != vk::Format::UNDEFINED,
                "texel descriptor without format (09508)"
            );
            let address = address_info(addr, range, format, null_desc);
            if ty == T::UNIFORM_TEXEL_BUFFER {
                DescPayload::UniformTexel(address)
            } else {
                DescPayload::StorageTexel(address)
            }
        }
        (T::ACCELERATION_STRUCTURE_KHR, Set0Src::Accel { addr, .. }) => {
            debug_assert!(
                addr != 0 || null_desc,
                "null TLAS descriptor without nullDescriptor"
            );
            DescPayload::Accel(addr)
        }
        (ty, src) => panic!("set0 {ty:?} binding cannot encode {src:?}"),
    }
}

// SAFETY: `out` is exactly one descriptor of `ty` and every handle in `src` is alive.
unsafe fn get_descriptor(
    ext: &ash::ext::descriptor_buffer::Device,
    ty: vk::DescriptorType,
    src: &Set0Src,
    null_desc: bool,
    ssbo_align: u64,
    out: &mut [u8],
) {
    let payload = descriptor_payload(ty, src, null_desc, ssbo_align);
    let data = match &payload {
        DescPayload::SampledImage(image) => vk::DescriptorDataEXT {
            p_sampled_image: image,
        },
        DescPayload::StorageImage(image) => vk::DescriptorDataEXT {
            p_storage_image: image,
        },
        DescPayload::Sampler(sampler) => vk::DescriptorDataEXT { p_sampler: sampler },
        DescPayload::StorageBuffer(address) => vk::DescriptorDataEXT {
            p_storage_buffer: address,
        },
        DescPayload::UniformTexel(address) => vk::DescriptorDataEXT {
            p_uniform_texel_buffer: address,
        },
        DescPayload::StorageTexel(address) => vk::DescriptorDataEXT {
            p_storage_texel_buffer: address,
        },
        DescPayload::Accel(addr) => vk::DescriptorDataEXT {
            acceleration_structure: *addr,
        },
    };
    let info = vk::DescriptorGetInfoEXT::default().ty(ty).data(data);
    unsafe { ext.get_descriptor(&info, out) };
}

pub(super) const IMAGE_CACHE_MAX_BYTES: usize = 64;
const IMAGE_CACHE_SETS: usize = 1024;
pub(super) const IMAGE_CACHE_WAYS: usize = 4;
const IMAGE_CACHE_ENTRIES: usize = IMAGE_CACHE_SETS * IMAGE_CACHE_WAYS;
const IMAGE_CACHE_WORDS: usize = IMAGE_CACHE_MAX_BYTES / 8;

/// Lookup counter shards: writer threads count on their own cache lines instead of all bouncing one.
const CACHE_SHARDS: usize = 16;

#[repr(align(64))]
#[derive(Default)]
struct PaddedHits {
    hits: AtomicU64,
    misses: AtomicU64,
}

static NEXT_SHARD: AtomicUsize = AtomicUsize::new(0);

fn shard() -> usize {
    thread_local! {
        static SHARD: usize = NEXT_SHARD.fetch_add(1, Ordering::Relaxed) % CACHE_SHARDS;
    }
    SHARD.with(|s| *s)
}

/// Hit and miss counts of one cache, one shard per group of threads.
struct HitShards(Box<[PaddedHits; CACHE_SHARDS]>);

impl HitShards {
    fn new() -> Self {
        Self(Box::new(std::array::from_fn(|_| PaddedHits::default())))
    }

    fn note(&self, hit: bool) {
        let s = &self.0[shard()];
        if hit {
            s.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            s.misses.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn sum(&self) -> (u64, u64) {
        self.0.iter().fold((0, 0), |(h, m), s| (h + s.hits.load(Ordering::Relaxed), m + s.misses.load(Ordering::Relaxed)))
    }
}

#[derive(Clone, Copy)]
pub(super) struct DescBytes {
    len: u16,
    bytes: [u8; DESC_BYTES_MAX],
}

impl DescBytes {
    fn zeroed(len: usize) -> Self {
        assert!(
            len <= DESC_BYTES_MAX,
            "descriptor of {len} B exceeds {DESC_BYTES_MAX}"
        );
        Self {
            len: len as u16,
            bytes: [0; DESC_BYTES_MAX],
        }
    }

    pub(super) fn as_slice(&self) -> &[u8] {
        &self.bytes[..self.len as usize]
    }

    #[cfg(test)]
    pub(super) fn from_slice(src: &[u8]) -> Self {
        let mut out = Self::zeroed(src.len());
        out.bytes[..src.len()].copy_from_slice(src);
        out
    }

    fn encode(desc_size: usize, encode: impl FnOnce(&mut [u8])) -> Self {
        let mut out = Self::zeroed(desc_size);
        encode(&mut out.bytes[..desc_size]);
        out
    }
}

fn validate_desc_sizes(geom: &Set0Geometry) -> BackendResult<()> {
    match geom
        .desc_size
        .iter()
        .enumerate()
        .find(|&(_, &size)| size > DESC_BYTES_MAX as u64)
    {
        Some((binding, size)) => Err(BackendError::Unsupported(format!(
            "set0 binding {binding} descriptor is {size} B, above the {DESC_BYTES_MAX} B host encode limit"
        ))),
        None => Ok(()),
    }
}

fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[repr(align(64))]
struct ImageCacheEntry {
    seq: AtomicU64,
    image_raw: AtomicU64,
    view_raw: AtomicU64,
    binding_and_len: AtomicU64,
    words: [AtomicU64; IMAGE_CACHE_WORDS],
}

impl ImageCacheEntry {
    fn empty() -> Self {
        Self {
            seq: AtomicU64::new(0),
            image_raw: AtomicU64::new(0),
            view_raw: AtomicU64::new(0),
            binding_and_len: AtomicU64::new(0),
            words: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }
}

// Lock-free 4-way set-associative seqlock cache of image-view descriptor bytes keyed by (ImageId raw, view, binding); every payload field is atomic.
pub(super) struct ImageDescCache {
    entries: Box<[ImageCacheEntry]>,
    hands: Box<[AtomicU8]>,
    lookups: HitShards,
}

impl ImageDescCache {
    pub(super) fn new() -> Self {
        Self {
            entries: (0..IMAGE_CACHE_ENTRIES)
                .map(|_| ImageCacheEntry::empty())
                .collect(),
            hands: (0..IMAGE_CACHE_SETS).map(|_| AtomicU8::new(0)).collect(),
            lookups: HitShards::new(),
        }
    }

    pub(super) fn set_index(image_raw: u64, view_raw: u64, binding: u32) -> usize {
        let h =
            mix64(image_raw ^ mix64(view_raw ^ mix64(u64::from(binding) ^ 0x9e37_79b9_7f4a_7c15)));
        (h as usize) & (IMAGE_CACHE_SETS - 1)
    }

    fn set_ways(&self, set: usize) -> &[ImageCacheEntry] {
        &self.entries[set * IMAGE_CACHE_WAYS..(set + 1) * IMAGE_CACHE_WAYS]
    }

    fn victim_way(&self, set: usize, ways: &[ImageCacheEntry]) -> usize {
        ways.iter()
            .position(|way| way.seq.load(Ordering::Relaxed) == 0)
            .unwrap_or_else(|| {
                usize::from(self.hands[set].fetch_add(1, Ordering::Relaxed)) & (IMAGE_CACHE_WAYS - 1)
            })
    }

    /// Lookups that found their bytes cached, and those that encoded them, oversize descriptors included.
    pub(super) fn stats(&self) -> (u64, u64) {
        self.lookups.sum()
    }

    fn read(
        entry: &ImageCacheEntry,
        image_raw: u64,
        view_raw: u64,
        binding_and_len: u64,
        desc_size: usize,
    ) -> Option<DescBytes> {
        let s1 = entry.seq.load(Ordering::Acquire);
        if s1 == 0 || s1 & 1 != 0 {
            return None;
        }
        if entry.image_raw.load(Ordering::Relaxed) != image_raw
            || entry.view_raw.load(Ordering::Relaxed) != view_raw
            || entry.binding_and_len.load(Ordering::Relaxed) != binding_and_len
        {
            return None;
        }
        let mut words = [0u64; IMAGE_CACHE_WORDS];
        let word_count = desc_size.div_ceil(8);
        for (dst, src) in words.iter_mut().zip(&entry.words).take(word_count) {
            *dst = src.load(Ordering::Relaxed);
        }
        fence(Ordering::Acquire);
        if entry.seq.load(Ordering::Relaxed) != s1 {
            return None;
        }
        let mut out = DescBytes::zeroed(desc_size);
        for (chunk, word) in out.bytes.chunks_mut(8).zip(&words).take(word_count) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        Some(out)
    }

    fn write(
        entry: &ImageCacheEntry,
        image_raw: u64,
        view_raw: u64,
        binding_and_len: u64,
        bytes: &DescBytes,
    ) {
        let s = entry.seq.load(Ordering::Relaxed);
        if s & 1 != 0
            || entry
                .seq
                .compare_exchange(s, s.wrapping_add(1), Ordering::Acquire, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
        fence(Ordering::Release);
        entry.image_raw.store(image_raw, Ordering::Relaxed);
        entry.view_raw.store(view_raw, Ordering::Relaxed);
        entry
            .binding_and_len
            .store(binding_and_len, Ordering::Relaxed);
        for (dst, chunk) in entry.words.iter().zip(bytes.as_slice().chunks(8)) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            dst.store(u64::from_le_bytes(word), Ordering::Relaxed);
        }
        let next = match s.wrapping_add(2) {
            0 => 2,
            n => n,
        };
        entry.seq.store(next, Ordering::Release);
    }

    pub(super) fn lookup_or_encode(
        &self,
        image_raw: u64,
        view_raw: u64,
        binding: u32,
        desc_size: usize,
        encode: impl FnOnce(&mut [u8]),
    ) -> DescBytes {
        if desc_size > IMAGE_CACHE_MAX_BYTES {
            self.lookups.note(false);
            return DescBytes::encode(desc_size, encode);
        }
        let set = Self::set_index(image_raw, view_raw, binding);
        let ways = self.set_ways(set);
        let binding_and_len = (u64::from(binding) << 32) | desc_size as u64;
        for way in ways {
            if let Some(bytes) = Self::read(way, image_raw, view_raw, binding_and_len, desc_size) {
                self.lookups.note(true);
                return bytes;
            }
        }
        self.lookups.note(false);
        let bytes = DescBytes::encode(desc_size, encode);
        let victim = &ways[self.victim_way(set, ways)];
        Self::write(victim, image_raw, view_raw, binding_and_len, &bytes);
        bytes
    }
}

/// A write with the bytes it leaves at its place.
#[derive(Clone, Copy)]
pub(super) struct Encoded {
    pub binding: u32,
    pub elem: u32,
    pub bytes: DescBytes,
}

/// Asks the driver for descriptors, and keeps those of images and samplers.
pub(super) struct DescEncoder {
    desc_size: [u64; SET0_BINDINGS],
    null_desc: bool,
    tlas_is_accel: bool,
    image_cache: ImageDescCache,
    sampler_bytes: RwLock<HashMap<u64, DescBytes>>,
    sampler_lookups: HitShards,
}

impl DescEncoder {
    /// Refuses descriptors larger than the room their bytes are made in.
    pub(super) fn new(geom: &Set0Geometry, null_desc: bool, tlas_is_accel: bool) -> BackendResult<Self> {
        validate_desc_sizes(geom)?;
        Ok(Self { desc_size: geom.desc_size, null_desc, tlas_is_accel, image_cache: ImageDescCache::new(), sampler_bytes: RwLock::new(HashMap::new()), sampler_lookups: HitShards::new() })
    }

    /// Lookups of samplers found and made, then of images.
    pub(super) fn cache_stats(&self) -> (u64, u64, u64, u64) {
        let (image_hits, image_misses) = self.image_cache.stats();
        let (sampler_hits, sampler_misses) = self.sampler_lookups.sum();
        (sampler_hits, sampler_misses, image_hits, image_misses)
    }

    // Published vk::Sampler handles live until DescriptorManager::drop, so the raw handle is ABA-safe.
    pub(super) fn lookup_or_encode_sampler(
        &self,
        sampler_raw: u64,
        desc_size: usize,
        encode: impl FnOnce(&mut [u8]),
    ) -> DescBytes {
        let cached = self
            .sampler_bytes
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&sampler_raw)
            .copied();
        self.sampler_lookups.note(cached.is_some());
        if let Some(bytes) = cached {
            return bytes;
        }
        let bytes = DescBytes::encode(desc_size, encode);
        *self
            .sampler_bytes
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(sampler_raw)
            .or_insert(bytes)
    }

    /// Writes the storage buffer descriptor of `src` into `out`, which has its size.
    pub(super) fn encode_storage_buffer(&self, device: &VkDevice, src: &Set0Src, out: &mut [u8]) {
        let caps = device.desc_buffer.as_ref().expect("descriptors have bytes only with VK_EXT_descriptor_buffer");
        // SAFETY: `src` names memory by address, and `out` has the size the device gave for the type.
        unsafe { get_descriptor(&caps.ext, vk::DescriptorType::STORAGE_BUFFER, src, self.null_desc, device.min_storage_buffer_offset_alignment, out) };
    }

    /// The bytes of one write.
    pub(super) fn encode(&self, device: &VkDevice, w: &Set0Write) -> DescBytes {
        let caps = device
            .desc_buffer
            .as_ref()
            .expect("descriptors have bytes only with VK_EXT_descriptor_buffer");
        let ty = set0_descriptor_type(w.binding, self.tlas_is_accel)
            .unwrap_or_else(|| panic!("set0 write to unknown binding {}", w.binding));
        let desc_size = self.desc_size[w.binding as usize] as usize;
        let ssbo_align = device.min_storage_buffer_offset_alignment;
        let null_desc = self.null_desc;
        let producer = |out: &mut [u8]| unsafe {
            get_descriptor(&caps.ext, ty, &w.src, null_desc, ssbo_align, out)
        };
        match w.src {
            Set0Src::Sampler(sampler) => {
                self.lookup_or_encode_sampler(ash::vk::Handle::as_raw(sampler), desc_size, producer)
            }
            Set0Src::Image { view, image_id } => self.image_cache.lookup_or_encode(
                image_id.map_or(0, ImageId::raw),
                ash::vk::Handle::as_raw(view),
                w.binding,
                desc_size,
                producer,
            ),
            _ => DescBytes::encode(desc_size, producer),
        }
    }
}
