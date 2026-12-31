use vesuvite_core::faults::{FaultCounter, FaultKind};

#[allow(unused_imports)]
use super::*;
use crate::packets::check::at as check;

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use.
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<PlacedRef> {
    #[cfg(feature = "diagnostics")]
    let raw = *desc;
    let key = placed_desc_key(desc);
    // How many resources the filler alone would have added (a count for
    // the log: `placed_filler_twins`).
    #[cfg(feature = "diagnostics")]
    if raw != key {
        let mut seen = PLACED_RAW.lock().unwrap_or_else(|e| e.into_inner());
        if seen.insert((address, raw)) {
            let others = seen.range((address, [0; 14])..=(address, [u32::MAX; 14])).filter(|(_, r)| {
                let mut blank = *r;
                blank[1] = 0;
                blank[13] = 0;
                blank == key
            });
            if others.count() > 1 {
                PLACED_TWINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    texture_at_table(address, &key)
}

/// [`texture_at`] from the shared `PLACED_TEXTURES` table (expects
/// canonicalized `desc` from [`placed_desc_key`]).
pub(super) fn texture_at_table(address: u64, desc: &[u32; 14]) -> Option<PlacedRef> {
    let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(placed) = map.get(&(address, *desc)) {
        check::PLACED.looked((address, *desc), Some(standing(placed.this() as usize)));
        return Some(PlacedRef::new(placed.clone()));
    }
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let mut out = std::ptr::null();
    let made = create_at_address(
        std::ptr::null(),
        address,
        &d,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    if made != S_OK {
        return None;
    }
    let placed = Placed::new(out, placed_bytes(desc).unwrap_or(0));
    map.insert((address, *desc), placed.clone());
    check::PLACED.changed((address, *desc), Some(standing(out as usize)));
    check::PLACED.looked((address, *desc), Some(standing(out as usize)));
    crate::descriptor::cardrec::changed(crate::descriptor::cardrec::now::Key::At(address));
    crate::texture::placed_in_host_written(address, desc);
    resource(out)
        .host
        .placed
        .store(true, std::sync::atomic::Ordering::Release);
    // Views placed at the memory of the title's own object there show what
    // that object's events put there: so does this texture's host copy.
    if fills(&d) {
        let covered = ADDRESSED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&address)
            .into_iter()
            .flatten()
            .any(|&o| evented(o as This) && footprint(&resource(o as This).desc).is_some_and(|f| within(out, f.size)));
        if covered {
            resource(out).host.evented.store(true, std::sync::atomic::Ordering::Relaxed);
            crate::texevents::object_created(out, Creation::PlacedView);
        }
    }
    let placed = PlacedRef::new(placed);
    // The lists' table is asked with ours let go.
    drop(map);
    if !fills(&d) {
        target_from_view(address, desc);
    }
    Some(placed)
}

static TARGETS_FROM_VIEWS: FaultCounter = FaultCounter::new(FaultKind::Count, "gpu.lists", "targets_made_by_views_while_held")
    .what("textures the host writes made for a placed view while other lists held packets, which find them by address from then on");

/// A target entered [`TARGETS_AT`] for a placed view, which nothing orders against the lists that hold packets: counted if any but the one this thread runs does.
fn target_from_view(address: u64, desc: &[u32; 14]) {
    let running = crate::list::running();
    let holding = crate::list::pending().map_or(0, |lists| lists.serials().count());
    if holding <= usize::from(running) {
        return;
    }
    let made = TARGETS_FROM_VIEWS.hit();
    if made <= 16 {
        tracing::warn!(
            address = format_args!("{address:#x}"),
            holding,
            by_a_packet = running,
            ?desc,
            made,
            "placed views: a texture the host writes was made while other lists held packets; their lookups at its address find it from now on (said for the first 16; counted)"
        );
    }
}
