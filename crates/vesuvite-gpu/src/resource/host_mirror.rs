#[allow(unused_imports)]
use super::*;

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
pub(crate) fn host_resource(this: This) -> Option<vesuvite_gpu_abi::ImageId> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, true)?;
    Some(host.image)
}

/// A title texture's host copy, shared, for a list to hold.
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).map(|made| made.0)
}

/// A title texture's host copy and twin, made now if this is its first use,
/// in one ask ([`hosted`]): what a use passes down to the steps that need
/// either. Asking is a use.
pub(crate) fn host_side(this: This) -> Option<Made> {
    if this.is_null() {
        return None;
    }
    hosted(this, true)
}

pub(crate) fn host_exists(this: This) -> bool {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return false;
    }
    if r.host.made_ready.load(Acquire) {
        return true;
    }
    if r.host.refused.load(Relaxed) {
        return false;
    }
    hosted(this, true).is_some()
}

/// Whether the host wrote texture `this` by a copy or resolve
/// ([`Hosted::host_written`]). `this` is a live resource.
pub(crate) fn host_wrote(this: This) -> bool {
    !this.is_null() && resource(this).host.host_written.load(std::sync::atomic::Ordering::Relaxed)
}

/// The host writes texture `this` by a copy or resolve: whether it had not
/// before.
pub(crate) fn note_host_written(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    let first = !r.host.host_written.swap(true, std::sync::atomic::Ordering::AcqRel);
    if let Some((tex, _)) = r.host.made.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        tex.mark_always_dirty();
    }
    first
}

/// Diagnostics: whether a title texture's host copy is fed by the title's
/// events (`None`: no host copy), asked without counting as a use.
#[cfg(feature = "diagnostics")]
pub(crate) fn host_copy_fed(this: This) -> Option<bool> {
    if this.is_null() {
        return None;
    }
    resource(this).host.made.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|(h, _)| h.fed())
}

/// A title texture's host copy if it is made, without making it.
pub(crate) fn host_copy_made(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, false).map(|made| made.0)
}

/// Whether `this` is one of our resources (a pointer the title hands back).
pub(crate) fn is_resource(this: This) -> bool {
    // SAFETY: the caller's pointer is an object of ours or null.
    !this.is_null() && unsafe { (*this).table() } == RESOURCE_FUNCTIONS.0.as_ptr()
}

/// The host's description of the texture the title describes with `desc`:
/// what [`host_texture`] makes it with.
pub(super) fn host_desc(desc: &ResourceDesc) -> ResourceDesc {
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    // The host copy loses the unordered access: shaders write a colour
    // twin instead ([`Twin`]).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    d
}

/// The account's count a streamed placement of kind `how` is in, and whether it was placed on 4 KiB.
fn streamed_counts(how: u32, saved: u64) -> (Option<usize>, bool) {
    let kind = match how {
        1 => Some(crate::cardmem::PAST_TARGET),
        3 => Some(crate::cardmem::OWN_HEAP),
        _ => None,
    };
    (kind, how == 2 || saved > 0)
}

fn count_streamed(how: u32, saved: u64) {
    let (kind, small) = streamed_counts(how, saved);
    if let Some(kind) = kind {
        crate::cardmem::add(kind, 1);
    }
    crate::cardmem::add(crate::cardmem::PLACED, 1);
    if small {
        crate::cardmem::add(crate::cardmem::PLACED_SMALL, 1);
        crate::cardmem::add(crate::cardmem::PLACED_SMALL_SAVED, saved);
    }
}

pub(super) fn streamed_host_texture_with(
    backend: &dyn vesuvite_gpu_abi::HostBackend,
    desc: &ResourceDesc,
    state: u32,
    may_grow: bool,
) -> Option<(vesuvite_gpu_abi::ImageId, u64)> {
    if desc.dimension == BUFFER {
        return None;
    }
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if desc.flags & DEPTH != 0 && desc.flags & UNORDERED != 0 {
        DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let d = host_desc(desc);
    let abi_d = to_abi_desc(&d);
    let (image, info) = match backend.alloc_streamed_image(&abi_d, state, may_grow) {
        Ok(made) => made,
        Err(e) => {
            crate::texevents::losses::lost(crate::texevents::losses::Loss::ImageNotMade, || {
                format!("{}x{}x{} levels {} format {}: {e}", d.width, d.height, d.depth_or_array_size, d.mip_levels, d.format)
            });
            return None;
        }
    };
    count_streamed(info.how, info.saved);
    backend.set_image_debug_name(image, &format!("placed texture {}x{} f{}", d.width, d.height, d.format));
    Some((image, info.bytes))
}

pub(super) fn streamed_host_texture(desc: &ResourceDesc, state: u32) -> Option<(vesuvite_gpu_abi::ImageId, u64)> {
    if desc.dimension == BUFFER {
        return None;
    }
    let host = crate::host::host()?;
    let grow = crate::cardmem::may_grow(vesuvite_gpu_abi::STREAMED_BLOCK);
    streamed_host_texture_with(host.backend(), desc, state, grow)
}

/// A member of the alias pool is placed in its slot of the pool's heap (`crate::poolheap::image`), and the heap's guard comes back for the host copy to hold.
pub(super) fn host_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    title: Option<&[u32]>,
    at: usize,
) -> Option<(vesuvite_gpu_abi::ImageId, Box<[u32]>, Option<std::sync::Arc<crate::poolheap::HeapGuard>>)> {
    let Some(title) = title else {
        let (image, _) = streamed_host_texture(desc, state)?;
        return Some((image, Box::default(), None));
    };
    if desc.dimension == BUFFER {
        return None;
    }
    let host = crate::host::host()?;
    let backend = host.backend();
    let d = host_desc(desc);
    const TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if desc.flags & DEPTH != 0 && desc.flags & UNORDERED != 0 {
        DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let clear_value = (!clear.is_null()).then(|| {
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        let fmt = vesuvite_gpu_abi::DxgiFormat(value[0]);
        if d.flags & DEPTH != 0 {
            vesuvite_gpu_abi::ClearValue::DepthStencil {
                format: fmt,
                depth: f32::from_bits(value[1]),
                stencil: (value[2] & 0xff) as u8,
            }
        } else {
            vesuvite_gpu_abi::ClearValue::Color {
                format: fmt,
                rgba: [
                    f32::from_bits(value[1]),
                    f32::from_bits(value[2]),
                    f32::from_bits(value[3]),
                    f32::from_bits(value[4]),
                ],
            }
        }
    });
    let abi_d = to_abi_desc(&d);
    let mut casts = crate::formatviews::casts_for(d.format, d.flags, d.sample_count, title);
    if !casts.is_empty() && !crate::formatviews::casting() {
        crate::formatviews::add(crate::formatviews::N::NoCap, 1);
        casts.clear();
    }
    let castable: Vec<vesuvite_gpu_abi::DxgiFormat> = casts.iter().map(|&f| vesuvite_gpu_abi::DxgiFormat(f)).collect();
    let name = |image| {
        backend.set_image_debug_name(image, &format!("texture {}x{} f{} flags {:#x}", d.width, d.height, d.format, d.flags));
    };
    if at != 0
        && let Some(slot) = crate::poolheap::image(at, &abi_d, &casts)
        && let Some(image) = crate::poolheap::place_image(backend, &slot, &abi_d, state, &castable, clear_value)
    {
        name(image);
        return Some((image, casts.into_boxed_slice(), Some(slot.heap)));
    }
    let mut made = backend.create_image(vesuvite_gpu_abi::MemoryPool::Textures, &abi_d, state, &castable, clear_value);
    if !casts.is_empty() && made.is_err() {
        crate::formatviews::add(crate::formatviews::N::Failed, 1);
        casts.clear();
        made = backend.create_image(vesuvite_gpu_abi::MemoryPool::Textures, &abi_d, state, &[], clear_value);
    }
    match made {
        Ok(image) => {
            name(image);
            Some((image, casts.into_boxed_slice(), None))
        }
        Err(e) => {
            tracing::warn!(error = %e, desc = ?d, layout = state, "no host texture");
            None
        }
    }
}

/// A texture's console memory and description; `None` for buffers and for
/// an object at a loaded handle, which has no memory.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER && !matches!(r.backing, Backing::Handle(_))).then(|| (r.data().cast_const(), r.desc))
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

#[cfg(test)]
mod streamed_count_tests {
    use super::streamed_counts;
    use crate::cardmem::{OWN_HEAP, PAST_TARGET};

    #[test]
    fn streamed_kinds_and_small_pages() {
        assert_eq!(streamed_counts(0, 0), (None, false));
        assert_eq!(streamed_counts(1, 0), (Some(PAST_TARGET), false));
        assert_eq!(streamed_counts(1, 4096), (Some(PAST_TARGET), true));
        assert_eq!(streamed_counts(2, 61440), (None, true));
        assert_eq!(streamed_counts(3, 0), (Some(OWN_HEAP), false));
    }
}

#[cfg(test)]
mod streamed_image_retire_tests {
    use crate::reclaim::{Reclaimed, ReclaimEpoch};
    use vesuvite_gpu_abi::ImageId;

    fn epoch() -> ReclaimEpoch<Reclaimed> {
        ReclaimEpoch::with_kinds(Reclaimed::kind)
    }

    fn image(index: u32) -> Reclaimed {
        Reclaimed::Image(ImageId::from_parts(index, 1))
    }

    #[test]
    fn a_streamed_image_retired_under_a_live_list_waits_for_it_and_for_the_queues() {
        let host = epoch();
        let list = host.begin();
        assert!(host.retire_now([3, 0, 0], [image(1)]).ready.is_empty());
        assert_eq!(host.report().kinds[image(1).kind()], 1);
        assert!(host.reap([3, 0, 0]).ready.is_empty(), "the queues are done but the list is still recording");
        assert!(host.is_live(list));
        let ended = host.end(list).ready;
        assert_eq!(ended.len(), 1, "released the moment the list ends, the queues having reached its batch");
        assert_eq!(host.report().waiting, 0);
    }

    #[test]
    fn a_streamed_image_retired_after_its_list_ended_waits_for_the_queues_only() {
        let host = epoch();
        let list = host.begin();
        assert!(host.end(list).ready.is_empty());
        assert!(host.retire_now([2, 0, 0], [image(2)]).ready.is_empty());
        assert!(host.reap([1, 0, 0]).ready.is_empty(), "the batch that reads it is still running");
        assert_eq!(host.reap([2, 0, 0]).ready.len(), 1);
        assert_eq!(host.report().waiting, 0);
    }

    #[test]
    fn a_streamed_image_nothing_holds_is_released_by_its_own_retire() {
        let host = epoch();
        assert_eq!(host.retire_now([0; 3], [image(3)]).ready.len(), 1);
        assert_eq!(host.report().waiting, 0);
    }

    #[test]
    fn a_list_begun_after_the_retire_does_not_hold_the_image() {
        let host = epoch();
        let first = host.begin();
        assert!(host.retire_now([0; 3], [image(4)]).ready.is_empty());
        let second = host.begin();
        assert_eq!(host.end(first).ready.len(), 1, "only the list live at the retire holds it");
        assert!(host.is_live(second));
    }
}
