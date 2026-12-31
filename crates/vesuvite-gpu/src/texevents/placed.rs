#[allow(unused_imports)]
use super::*;

/// `f` with `size` bytes from `address` of which only the pieces `runs` (offset, length) are read from title memory, the bytes between them being whatever this thread's buffer held; also the bytes of the runs not there. None, with `f` not called, where a run cannot be read ([`with_runs_by`]).
pub(super) fn with_runs<R>(address: u64, size: usize, runs: &[(u64, u64)], reader: Reader, f: impl FnOnce(&[u8]) -> R) -> Option<(R, u64)> {
    let claim = crate::titleread::release_epoch();
    with_runs_by(address, size, runs, reader, f, |src, dst| {
        crate::titleread::read_resident_since(claim, src, dst, crate::titleread::Site::TextureRuns)
    })
}

/// [`with_runs`] with the run reader given (every read, whole runs and pages, under one claim): a run not all committed is read page by page ([`read_pages`]), its uncommitted pages (unstreamed mip tiles) as zeros; a release met anywhere cancels the read with no fault; one committed or discarded that cannot be read is a fault, counted in `UNREADABLE`, and the read is cancelled.
pub(super) fn with_runs_by<R>(
    address: u64,
    size: usize,
    runs: &[(u64, u64)],
    reader: Reader,
    f: impl FnOnce(&[u8]) -> R,
    read_run: impl Fn(usize, &mut [u8]) -> crate::titleread::Readout,
) -> Option<(R, u64)> {
    use crate::titleread::Readout;
    READ.with(|buffer| {
        let mut buffer = buffer.borrow_mut();
        if buffer.len() < size {
            buffer.resize(size, 0);
        }
        let bytes = &mut buffer[..size];
        let mut missing = 0;
        for &(at, len) in runs {
            let (at, len) = (at as usize, len as usize);
            let Some(piece) = bytes.get_mut(at..at + len) else { continue };
            let from = address as usize + at;
            let refused = match read_run(from, piece) {
                Readout::Read => continue,
                Readout::NotCommitted => read_pages(from, piece, &read_run),
                out => Err(out),
            };
            let hole_bytes = match refused {
                Ok(hole_bytes) => hole_bytes,
                Err(Readout::Released) => return None,
                Err(_) => {
                    add(UNREADABLE + reader as usize, 1);
                    return None;
                }
            };
            missing += hole_bytes;
        }
        Some((f(bytes), missing))
    })
}

/// Reads `dst` from title memory at `src` a page (`crate::pager::PAGE`) at a time: an uncommitted page as zeros (returning their byte count), a resident one as it is; the first other readout (released, discarded, unreadable) ends it.
fn read_pages(
    src: usize,
    dst: &mut [u8],
    read_run: &impl Fn(usize, &mut [u8]) -> crate::titleread::Readout,
) -> Result<u64, crate::titleread::Readout> {
    use crate::titleread::Readout;
    let mut done = 0;
    let mut missing = 0u64;
    while done < dst.len() {
        let at = src + done;
        let len = (crate::pager::PAGE - at % crate::pager::PAGE).min(dst.len() - done);
        let page = &mut dst[done..done + len];
        match read_run(at, page) {
            Readout::Read => {}
            Readout::NotCommitted => {
                page.fill(0);
                missing += len as u64;
            }
            out => return Err(out),
        }
        done += len;
    }
    Ok(missing)
}

/// Diagnostics: the levels an entry shows were not all there at its read
/// (`missing` bytes of them, read as zeros): counted, and followed until a
/// later event at the address or the entry's release ([`NOT_THERE`]), so
/// the report says how long such zeros were shown. Called with the
/// registry's lock held.
#[cfg(feature = "diagnostics")]
pub(super) fn not_there(shard: &AddrShard, entry: (u64, u64), shape: &Shape, missing: u64, at_drain: bool, frame: u64) {
    if missing == 0 {
        return;
    }
    add(MISSING_READS, 1);
    add(MISSING_BYTES, missing);
    let shown: u64 = shape.runs.iter().map(|r| r.1).sum();
    let seen = format!(
        "{missing:#x} of the {shown:#x} bytes of its shown levels not there at its {} read",
        if at_drain { "drain's" } else { "event's" },
    );
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) < 16 {
        tracing::warn!(
            entry = %described_in(shard, entry.0, frame),
            seen = %seen,
            "texture events: the levels an entry shows were not all there at its read (zeros shown until a later \
             event at its address or its release; followed)"
        );
    }
    follow(NOT_THERE, entry, None, frame, seen);
}

/// Diagnostics: the first title level of `shape` from which every level's
/// bytes at `address` are there now (by 64 KiB block,
/// `crate::texture::mapped_bytes`), the levels from `l` on being the pieces
/// [`runs`] gives for `l` (the smaller levels first in each slice). Where
/// the layout's slices are not the title's (3D, thick), all or nothing.
/// `crate::texlevels::NONE_THERE`: not even the smallest level.
#[cfg(feature = "diagnostics")]
pub(super) fn complete_from(address: u64, shape: &Shape) -> u32 {
    let there = |pieces: &[(u64, u64)]| {
        pieces.iter().all(|&(at, len)| crate::texture::mapped_bytes((address + at) as *const u8, len as usize) >= len)
    };
    (shape.held..shape.layout.desc.mips.max(shape.held + 1))
        .find(|&level| match runs(&shape.layout, level) {
            Some(pieces) => there(&pieces),
            None => level == shape.held && there(&shape.runs),
        })
        .unwrap_or(crate::texlevels::NONE_THERE)
}

/// Diagnostics, `crate::draw` `readable`: a stage binds `view` (a placed
/// view of the registry's): its levels against those its host texture has
/// bytes of (`crate::texlevels`).
#[cfg(feature = "diagnostics")]
pub(super) fn drawn(view: &View, e: &Entry) {
    let View::Placed(_, _, desc) = view else { return };
    let mips = e.shape.layout.desc.mips;
    let first = crate::resource::first_mip(desc);
    let end = if desc[5] == u32::MAX { mips } else { first.saturating_add(desc[5]).min(mips) };
    let held = e.shape.held;
    let shown = first.max(held);
    let present = e.hosted.present.load(Relaxed);
    let kind = if present == crate::texlevels::NEVER_READ {
        if e.hosted.ready() { crate::texlevels::NEVER } else { crate::texlevels::NOT_DRAINED }
    } else if present > shown {
        crate::texlevels::MISSING
    } else if e.hosted.ready() {
        crate::texlevels::FULL
    } else {
        crate::texlevels::NOT_DRAINED
    };
    let tex = || {
        let (width, height, slices, levels, format) = crate::resource::ResourceDesc::brief_of(&e.key);
        crate::texlevels::Tex {
            address: address(desc),
            bytes: e.shape.len,
            width,
            height,
            slices,
            mips: levels,
            format,
            registry: true,
        }
    };
    crate::texlevels::bound(kind, first < held, tex, (first, end), held, present);
}

/// Diagnostics, `crate::draw` `readable`: a stage binds a view of the
/// texture object `resource`: of a host copy the title's events feed,
/// whether pages were not there at its last fill (`crate::texlevels`). A
/// use of one no statement fed is counted by `crate::texture::used`.
#[cfg(feature = "diagnostics")]
pub(crate) fn drawn_object(resource: crate::object::This) {
    if resource.is_null() || !crate::resource::evented(resource) {
        return;
    }
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    let missing = with_objects(|o| o.seen.get(&(resource as usize)).map_or(0, |s| s.missing));
    let kind = match crate::resource::host_copy_fed(resource) {
        Some(true) if missing > 0 => crate::texlevels::OBJ_MISSING,
        Some(true) => crate::texlevels::OBJ_FED,
        _ => return,
    };
    let (width, height, slices, mips, format) = desc.brief();
    let tex = || crate::texlevels::Tex {
        address: memory as u64,
        bytes: crate::resource::texture_layout(&desc).and_then(|t| t.planes.first().map(|p| p.layout.size)).unwrap_or(0),
        width,
        height,
        slices,
        mips,
        format,
        registry: false,
    };
    crate::texlevels::bound(kind, false, tex, (0, mips), 0, 0);
}

/// Whether `view` is a texture view the registry takes that names no memory (address 0; [`placed`]).
pub(crate) fn unplaced(view: &View) -> bool {
    matches!(view, View::Placed(false, _, desc) if takes(view) && address(desc) == 0)
}

/// Device method 0x230 wrote `view` (a texture view the registry takes,
/// [`takes`]): the levels it shows go up, into the host texture made for
/// them or into the entry's own. Called before the record is written, so a
/// copy of the record finds the entry.
pub(crate) fn placed(view: &View) {
    let View::Placed(false, resource, desc) = view else { return };
    // (Thousands a second while the title streams: the profile's long
    // frames are runs of these.)
    let _zone = vesuvite_tracy::zone!("texture events: a view placed");
    let _one = EVENT.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    let address = address(desc);
    // A mip slot's texture object before its first levels: no memory
    // (`tex_mip_slot_texture_create_unplaced` 0x14501F1A0 views GPU
    // address 0, with 15 levels and 4095 slices, unclamped). The title
    // reads it only after the swap-in gave it a handle and wrote the view
    // again; until then its slot is null.
    if address == 0 {
        add(NO_MEMORY, 1);
        return;
    }
    // (A handle's views are `crate::mips::view`'s.)
    if crate::mips::is_handle(address) {
        return;
    }
    // A loaded texture of a resource's chunks is at a handle: a view in a
    // resource's chunk is counted (`crate::mips::arena_texture`, must be 0),
    // and served as before.
    if crate::pager::in_arena(address as usize, 1) {
        crate::mips::arena_texture(address, true, resource);
    }
    let key = crate::resource::placed_desc_key(resource);
    let first = crate::resource::first_mip(desc);
    let serial = SERIAL.fetch_add(1, Relaxed);
    let Some(shape) = shape(&key, first, false) else {
        add(NO_LAYOUT, 1);
        lost(Loss::NoLayout, || format!("placed {address:#x}, {}", losses::brief(&key)));
        registry().unplace(address);
        told(address);
        return;
    };
    let (kind, refill) = {
        let shard = registry().addr_bucket(address).lock.read().unwrap_or_else(|e| e.into_inner());
        match shard.entries.get(&address) {
            Some(e) if e.key == key && e.first == first => (AGAIN, Some(e.hosted.clone())),
            Some(e) if e.key == key => (LEVELS, None),
            Some(_) => (OTHER, None),
            None => (NEW, None),
        }
    };
    #[cfg(feature = "diagnostics")]
    let others: Vec<(u64, u64)> = {
        let reg = registry();
        let mut others = Vec::new();
        for a in reg.meeting(address, address + shape.len.max(1)) {
            if a != address {
                let shard = reg.addr_bucket(a).lock.read().unwrap_or_else(|e| e.into_inner());
                if let Some(e) = shard.entries.get(&a) {
                    others.push((a, e.serial));
                }
            }
        }
        if !others.is_empty() {
            add(OVERLAPS, 1);
        }
        others
    };
    add(EVENTS + kind, 1);
    let refilled = refill.is_some();
    let hosted = match refill {
        Some(h) => h,
        None => match Hosted::make(&shape, kind) {
            Some(h) => Arc::new(h),
            None => {
                add(REFUSED, 1);
                lost(Loss::NotDescribed, || format!("placed {address:#x}, {}: no host texture", losses::brief(&key)));
                registry().unplace(address);
                told(address);
                return;
            }
        },
    };
    hosted.book.name(Label::Placed { address });
    if shape.footprints(&hosted.desc).is_none() {
        add(REFUSED, 1);
        lost(Loss::NotDescribed, || format!("{}: no footprints", hosted.said()));
        registry().unplace(address);
        told(address);
        return;
    }
    let hash = None;
    let frame = crate::frame::current();
    #[cfg(feature = "diagnostics")]
    let chain = if check_on() { crate::writers::title_chain() } else { Default::default() };
    {
        let bucket = registry().addr_bucket(address);
        let mut shard = bucket.lock.write().unwrap_or_else(|e| e.into_inner());
        let mut notify = false;
        // (The entry of a refill may have been given up since it was looked up: it is in again.)
        let there = refilled && shard.entries.get(&address).is_some_and(|e| Arc::ptr_eq(&e.hosted, &hosted));
        if !there {
            hosted.enter();
            let replaced = shard.insert_entry(
                address,
                Entry {
                    key,
                    first,
                    serial,
                    kind,
                    shape: shape.clone(),
                    hosted: hosted.clone(),
                    hash,
                    frame,
                    #[cfg(feature = "diagnostics")]
                    chain,
                },
            );
            if let Some(old) = replaced {
                old.hosted.leave();
            }
            notify = true;
        } else if let Some(e) = shard.entries.get_mut(&address)
            && Arc::ptr_eq(&e.hosted, &hosted)
        {
            (e.hash, e.frame, e.serial, e.kind) = (hash, frame, serial, kind);
            #[cfg(feature = "diagnostics")]
            {
                e.chain = chain;
            }
        }
        #[cfg(feature = "diagnostics")]
        for &other in &others {
            follow(OVERLAP, other, Some((address, serial)), frame, String::new());
        }
        hosted.queued.fetch_add(1, Relaxed);
        let late = Late::new(hosted, shape, address);
        with_queue(|q| {
            q.push_upload(late, frame);
            bucket.queued_uploads.fetch_add(1, Ordering::Release);
        });
        drop(shard);
        if notify {
            told(address);
        }
    }
    let _zone = vesuvite_tracy::zone!("texture events: the placement handed to the reader");
    wake_reader();
    #[cfg(feature = "diagnostics")]
    add(EVENT_US, began.elapsed().as_micros() as u64);
}
