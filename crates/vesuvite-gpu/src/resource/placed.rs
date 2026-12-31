#[allow(unused_imports)]
use super::*;

/// The kind of texture object [`object_at`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ObjectAt {
    /// One the host writes.
    HostWritten,
    /// One the title created at that address.
    Created,
}

/// `desc` (resource description words, of a texture of `mips` levels)
/// with its levels from `first` on as the whole texture: width and height
/// halved `first` times (at least 1), `first` fewer levels.
pub(crate) fn placed_desc_from(desc: &[u32; 14], first: u32, mips: u32) -> [u32; 14] {
    // SAFETY: 56 bytes in the description's layout.
    let mut d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    d.width = (d.width >> first.min(63)).max(1);
    d.height = (d.height >> first.min(31)).max(1);
    if d.dimension == TEXTURE_3D {
        d.depth_or_array_size = (u32::from(d.depth_or_array_size) >> first.min(31)).max(1) as u16;
    }
    d.mip_levels = mips.saturating_sub(first).clamp(1, u32::from(u16::MAX)) as u16;
    let mut out = [0u32; 14];
    // SAFETY: as above, into 56 bytes.
    unsafe { out.as_mut_ptr().cast::<ResourceDesc>().write_unaligned(d) };
    out
}

/// The console layout of plane 0 of a texture with the resource
/// description `desc` (words); `None` for a buffer or a description the
/// layout library does not know.
pub(crate) fn placed_layout(desc: &[u32; 14]) -> Option<texture::Layout> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let t = texture_layout(&d)?;
    Some(t.planes.first()?.layout.clone())
}

/// The description [`placed_host_texture`] makes the host texture of
/// `desc` (words) with; `None` for a buffer's. The host texture's
/// subresources and their footprints follow from it alone.
pub(crate) fn placed_host_desc(desc: &[u32; 14]) -> Option<vesuvite_gpu_abi::ResourceDesc> {
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    Some(to_abi_desc(&host_desc(&d)))
}

pub(crate) fn placed_host_texture(desc: &[u32; 14]) -> Option<(vesuvite_gpu_abi::ImageId, u64)> {
    const COPY_DEST: u32 = 0x400;
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    streamed_host_texture(&d, COPY_DEST)
}

#[cfg(test)]
pub(crate) fn placed_host_texture_with(
    backend: &dyn vesuvite_gpu_abi::HostBackend,
    desc: &[u32; 14],
) -> Option<(vesuvite_gpu_abi::ImageId, u64)> {
    const COPY_DEST: u32 = 0x400;
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    streamed_host_texture_with(backend, &d, COPY_DEST, true)
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// Kept until [`evict_placed`] takes the entry out, then until the lists that may name it ended.
pub(super) static PLACED_TEXTURES: std::sync::Mutex<std::collections::BTreeMap<(u64, [u32; 14]), std::sync::Arc<Placed>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The largest title-memory extent of any texture the table ever held: how far before an unmapped range an overlapping texture can start.
static PLACED_MAX_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A resource [`texture_at`] made, which the last holder of this releases.
pub(crate) struct Placed {
    this: usize,
    /// The bytes of title memory it takes from its address.
    bytes: u64,
}

impl Placed {
    pub(super) fn new(this: This, bytes: u64) -> std::sync::Arc<Self> {
        PLACED_MAX_BYTES.fetch_max(bytes, std::sync::atomic::Ordering::Relaxed);
        std::sync::Arc::new(Self { this: this as usize, bytes })
    }

    pub(crate) fn this(&self) -> This {
        self.this as This
    }
}

#[derive(Clone)]
pub(crate) struct PlacedRef(std::sync::Arc<Placed>);

impl PlacedRef {
    pub(crate) fn new(arc: std::sync::Arc<Placed>) -> Self {
        Self(arc)
    }

    pub(crate) fn as_arc(&self) -> &std::sync::Arc<Placed> {
        &self.0
    }
}

impl std::ops::Deref for PlacedRef {
    type Target = Placed;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Drop for Placed {
    fn drop(&mut self) {
        object::release_boxed::<Resource>(self.this());
    }
}

pub(super) fn placed_at(address: u64) -> Vec<PlacedRef> {
    PLACED_TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .range((address, [0; 14])..=(address, [u32::MAX; 14]))
        .map(|(_, p)| PlacedRef::new(p.clone()))
        .collect()
}

pub(crate) fn placed_guard(address: u64, resource: This) -> Option<PlacedRef> {
    PLACED_TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .range((address, [0; 14])..=(address, [u32::MAX; 14]))
        .find(|(_, p)| p.this() == resource)
        .map(|(_, p)| PlacedRef::new(p.clone()))
}

pub(crate) fn evict_placed(start: u64, end: u64) -> usize {
    if end <= start {
        return 0;
    }
    let from = start.saturating_sub(PLACED_MAX_BYTES.load(std::sync::atomic::Ordering::Relaxed));
    let evicted: Vec<((u64, [u32; 14]), std::sync::Arc<Placed>)> = {
        let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<_> = map
            .range((from, [0; 14])..(end, [0; 14]))
            .filter(|((a, _), p)| *a >= start || a.saturating_add(p.bytes) > start)
            .map(|(k, _)| *k)
            .collect();
        keys.into_iter()
            .filter_map(|k| {
                let gone = map.remove(&k)?;
                crate::packets::check::at::PLACED.changed(k, None);
                Some((k, gone))
            })
            .collect()
    };
    if evicted.is_empty() {
        return 0;
    }
    crate::list::placed_evicted();
    let count = evicted.len();
    let mut addresses: Vec<u64> = evicted.iter().map(|((a, _), _)| *a).collect();
    addresses.dedup();
    let reaped = crate::reclaim::HOST
        .retire_now(crate::frame::submitted(), evicted.into_iter().map(|(_, p)| crate::reclaim::Reclaimed::boxed(p)));
    for a in addresses {
        object_changed(a);
    }
    crate::reclaim::release(reaped.ready);
    count
}

/// The placed textures asked for with filler words set, as asked
/// (address and description): for [`PLACED_TWINS`]. Diagnostics builds
/// only: the filler is whatever the title's stack held, so the set has an
/// entry for every value it ever saw there and none ever leaves it, and
/// only the memory line reads the count.
#[cfg(feature = "diagnostics")]
pub(super) static PLACED_RAW: std::sync::Mutex<std::collections::BTreeSet<(u64, [u32; 14])>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Placed textures asked for a second time with other filler words in
/// their description: each was a second resource and host copy before the
/// filler was left out of the key ([`texture_at`]).
#[cfg(feature = "diagnostics")]
pub(super) static PLACED_TWINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`PLACED_TWINS`]. Read by the memory line (`crate::copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn placed_filler_twins() -> u64 {
    PLACED_TWINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The bytes of title memory a texture with the resource description
/// `desc` (as words) takes where the title placed it; `None` for a buffer
/// and for a description without a size.
pub(crate) fn placed_bytes(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    footprint(&d).map(|f| f.size)
}

/// Normalizes a placed resource description for keying: words 1 and 13 are
/// struct padding (after `dimension`, and at the end) where the title leaves
/// uninitialized stack values, so two views of the same texture can differ
/// only there.
pub(crate) fn placed_desc_key(desc: &[u32; 14]) -> [u32; 14] {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    key
}

/// The bytes of title memory the mips from `first` on of a texture with the
/// resource description `desc` take where the title placed it. A title that
/// streams textures describes every mip of them and has memory for the ones
/// it streamed in, which a view of it shows: the title puts the
/// next texture right behind a 1024x1024 one of which 128x128 is there.
/// (Taken for as long as its description, such a texture lay over its
/// neighbours: 109,638 views were taken for stale in 8 minutes and showed
/// nothing from then on, and 700 KB were read for the 12 KB there.)
pub(crate) fn placed_bytes_from(desc: &[u32; 14], first: u32) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if first == 0 || d.dimension == BUFFER {
        return placed_bytes(desc);
    }
    let whole = placed_bytes(desc)?;
    let Some(t) = texture_layout(&d).filter(|t| t.planes.len() == 1) else {
        return Some(whole);
    };
    let bytes = t.planes[0].layout.bytes_from(first);
    Some(bytes.next_multiple_of(t.alignment.max(1)).min(whole))
}

/// The first mip a placed texture's view shows. Every view kind with
/// levels has it in the same word (2D, 2D array, 3D, cube, cube array), and
/// the title's rewrite after a mip swap (`desc_rewrite_texture_srv_mip_range`
/// 0x144ECC510) writes it into each: a 2D array view also for a texture of
/// one slice (its flag at +69 bit 7).
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    const TEXTURE_2D: u32 = 4;
    const TEXTURE_2D_ARRAY: u32 = 5;
    const TEXTURE_3D: u32 = 8;
    const TEXTURE_CUBE: u32 = 9;
    const TEXTURE_CUBE_ARRAY: u32 = 10;
    match *view {
        [_, TEXTURE_2D | TEXTURE_2D_ARRAY | TEXTURE_3D | TEXTURE_CUBE | TEXTURE_CUBE_ARRAY, _, _, first, ..] => {
            first.min(15)
        }
        _ => 0,
    }
}

/// A buffer of `len` bytes at `address`, made as the title makes one (device method 0x428, its device passed); it goes with the object's own release.
#[cfg(test)]
pub(crate) fn test_buffer_at(address: u64, len: u64) -> This {
    static DEVICE: u64 = 0;
    let desc = ResourceDesc { dimension: BUFFER, alignment: 0, width: len, height: 1, depth_or_array_size: 1, mip_levels: 1, format: 0, sample_count: 1, sample_quality: 0, layout: 1, flags: 0 };
    let mut out = std::ptr::null();
    let made = create_at_address(std::ptr::from_ref(&DEVICE).cast(), address, &desc, 0, std::ptr::null(), &RESOURCE_IIDS[0], &mut out);
    assert_eq!(made, S_OK);
    out
}

#[cfg(test)]
pub(crate) fn test_hosted_texture(address: u64, desc: &[u32; 14], image: vesuvite_gpu_abi::ImageId) -> std::sync::Arc<Placed> {
    let key = placed_desc_key(desc);
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { key.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let mut out = std::ptr::null();
    let made = create_at_address(std::ptr::null(), address, &d, 0, std::ptr::null(), &RESOURCE_IIDS[0], &mut out);
    assert_eq!(made, S_OK);
    test_show(out, (std::sync::Arc::new(HostTexture::new(image, 0)), None));
    Placed::new(out, 0)
}

/// Gives texture `this` a host side as its making does.
#[cfg(test)]
pub(crate) fn test_show(this: This, side: Made) {
    let host = &resource(this).host;
    host.cell.made(&side, None);
    *host.made.lock().unwrap_or_else(|e| e.into_inner()) = Some(side);
    host.made_ready.store(true, std::sync::atomic::Ordering::Release);
}

/// Whether anything tried to make the host side of texture `this`: there, or refused.
#[cfg(test)]
pub(crate) fn test_tried(this: This) -> bool {
    let host = &resource(this).host;
    host.refused.load(std::sync::atomic::Ordering::Relaxed) || host.made.lock().unwrap_or_else(|e| e.into_inner()).is_some()
}

/// A texture object of the title's at `address`, made as the title makes one (device method 0x428, its device passed).
#[cfg(test)]
pub(crate) fn test_texture_at(address: u64, desc: &[u32; 14]) -> This {
    static DEVICE: u64 = 0;
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let mut out = std::ptr::null();
    assert_eq!(create_at_address(std::ptr::from_ref(&DEVICE).cast(), address, &d, 0, std::ptr::null(), &RESOURCE_IIDS[0], &mut out), S_OK);
    out
}

/// `this` ends as at the title's last Release, but its memory is given back to nobody: [`test_begins_in`] puts the next object there.
#[cfg(test)]
pub(crate) fn test_ends_in_place(this: This) {
    // SAFETY: a boxed resource whose only reference this is; nothing looks at it until another is written there.
    unsafe { std::ptr::drop_in_place(this.cast_mut().cast::<Resource>()) };
}

/// A new texture object in the memory, so at the very pointer, of one that [ended](test_ends_in_place). It is in no table: only its pointer finds it.
#[cfg(test)]
pub(crate) fn test_begins_in(this: This, address: u64, desc: &[u32; 14]) {
    let heap = HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 };
    // SAFETY: 56 bytes in the description's layout.
    let desc = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let new = new_resource(desc, heap, 0, Backing::Address(address as *mut u8), 0, std::ptr::null(), &[]);
    // SAFETY: the memory of a boxed resource that has been dropped.
    unsafe { this.cast_mut().cast::<Resource>().write(*new) };
}

/// The first step of the last Release of `this`, before it is out of the table of textures. [`test_release`] does the rest.
#[cfg(test)]
pub(crate) fn test_begins_to_end(this: This) {
    resource(this).host.cell.end();
}

/// The title's last Release of `this`.
#[cfg(test)]
pub(crate) fn test_release(this: This) {
    object::release_boxed::<Resource>(this);
}

#[cfg(test)]
pub(crate) fn test_mark_evented(this: This) {
    if !this.is_null() {
        resource(this).host.evented.store(true, std::sync::atomic::Ordering::Release);
    }
}

/// A texture made at `address`: `by_title`, whose create runs lists first where one may find it, or as decoding makes one, with no list run ahead.
#[cfg(test)]
pub(crate) fn test_texture_made_at(address: u64, desc: &[u32; 14], by_title: bool) -> This {
    let device = if by_title { std::ptr::dangling() } else { std::ptr::null() };
    let mut out = std::ptr::null();
    assert_eq!(create_at_address(device, address, desc.as_ptr().cast(), 0, std::ptr::null(), &RESOURCE_IIDS[0], &mut out), S_OK);
    out
}

/// The end of `this` with no list run ahead of it, as a wait wrongly left out would have it.
#[cfg(test)]
pub(crate) fn test_ends(this: This) {
    assert_eq!(object::release_boxed::<Resource>(this), 0);
}

/// A committed texture of the title's, described as the title does, in the common layout.
#[cfg(test)]
pub(crate) fn test_committed_texture(desc: &[u32; 14]) -> This {
    let heap = HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 };
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let mut out = std::ptr::null();
    assert_eq!(create_committed(std::ptr::null(), &heap, 0, &d, 0, std::ptr::null(), &RESOURCE_IIDS[0], &mut out), S_OK);
    out
}
