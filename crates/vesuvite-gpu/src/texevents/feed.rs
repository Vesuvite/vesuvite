#[allow(unused_imports)]
use super::*;

/// Where one class of event counts its uploads: textures uploaded, their
/// bytes, and textures not uploaded, each two (by kind: a texture placed
/// views show, the title's own object).
/// `host_wrote`: whether a texture the host wrote is uploaded too (a
/// lock's write, [`lock_written`]) rather than left to the host.
pub(super) struct Counts {
    pub(super) textures: usize,
    pub(super) bytes: usize,
    pub(super) left: usize,
    pub(super) host_wrote: bool,
}

pub(super) const VIDEO_COUNTS: Counts =
    Counts { textures: VIDEO_TEXTURES, bytes: VIDEO_BYTES, left: VIDEO_LEFT, host_wrote: false };
pub(super) const UNMAP_COUNTS: Counts =
    Counts { textures: UNMAP_TEXTURES, bytes: UNMAP_BYTES, left: UNMAP_LEFT, host_wrote: false };
pub(super) const MADE_COUNTS: Counts = Counts { textures: MADE_TEXTURES, bytes: MADE_BYTES, left: MADE_LEFT, host_wrote: false };
pub(super) const LOCK_COUNTS: Counts = Counts { textures: LOCK_TEXTURES, bytes: LOCK_BYTES, left: LOCK_LEFT, host_wrote: true };

/// The texture memory at `address` (window B) goes up whole, read once,
/// into the host copy of every texture of `found` (textures the title fills
/// whose memory starts there, each detiled in its own layout), ahead of the
/// next submission's lists ([`take_objects`]):
/// at the event, never deferred. Each host copy uploaded is fed from then
/// on ([`serves`]). Not uploaded (counted by kind): a texture with
/// no host copy (its making fills it), one the host wrote (unless `counts`
/// takes those: a lock's write), one with no
/// console layout, a texture made for placed views that does not take its
/// contents from this memory's events. No event is skipped as a repeat.
/// With `from` above 0 only the levels from `from` of each slice go, and
/// only their runs of the memory are read ([`runs`]; a texture whose slices
/// are not the title's goes whole). The textures uploaded.
///
/// A texture of `found` with no host copy and a view waiting for one in the title's view heap gets its copy here (`crate::resource::host_copy_stated`), once the statement is recorded and with no lock of the objects' held: its making fills it from the statement ([`object_made`]), ahead of the next submission's lists.
pub(super) fn feed(address: u64, found: Vec<crate::resource::AtAddress>, fill: Fill, counts: &Counts, from: u32) -> usize {
    let held = found
        .into_iter()
        .map(|t| {
            let guard = t.placed.then(|| crate::resource::placed_guard(address, t.resource)).flatten();
            (t, guard)
        })
        .collect();
    feed_held(address, held, fill, counts, from)
}

pub(super) fn feed_held(
    address: u64,
    found: Vec<(crate::resource::AtAddress, Option<crate::resource::PlacedRef>)>,
    fill: Fill,
    counts: &Counts,
    from: u32,
) -> usize {
    let mut unmade = Vec::new();
    let uploaded = feed_made_held(address, found, fill, counts, from, &mut unmade);
    for (resource, _guard) in unmade {
        if crate::resource::host_copy_stated(resource) {
            #[cfg(feature = "diagnostics")]
            crate::descriptor::MAKINGS[crate::descriptor::COPY_AT_STATEMENT].fetch_add(1, Relaxed);
        }
    }
    uploaded
}

fn feed_made_held(
    address: u64,
    found: Vec<(crate::resource::AtAddress, Option<crate::resource::PlacedRef>)>,
    fill: Fill,
    counts: &Counts,
    from: u32,
    unmade: &mut Vec<(crate::object::This, Option<crate::resource::PlacedRef>)>,
) -> usize {
    let mut jobs = Vec::with_capacity(found.len());
    for (t, guard) in found {
        // A first use reads the texture's own memory, also one kept for older lists.
        if !matches!(fill, Fill::Made) {
            crate::packets::check::fed(t.resource, address);
        }
        let kind = usize::from(!t.placed);
        if t.placed && guard.is_none() {
            add(counts.left + kind, 1);
            continue;
        }
        let Some(host) = t.host else {
            add(counts.left + kind, 1);
            unmade.push((t.resource, guard));
            continue;
        };
        if !counts.host_wrote && crate::texture::host_wrote(t.resource as usize)
            || t.placed && !crate::resource::evented(t.resource)
        {
            add(counts.left + kind, 1);
            continue;
        }
        let key = t.resource as usize;
        let known = with_objects(|o| {
            o.fed.get(&key).filter(|f| std::ptr::eq(f.host.as_ptr(), Arc::as_ptr(&host))).map(|f| f.layout.clone())
        });
        let layout = known.or_else(|| {
            let layout = crate::resource::texture_layout(&t.desc)?.planes.first()?.layout.clone();
            if layout.desc.swizzle.xor() {
                return None;
            }
            with_objects(|o| {
                o.fed.insert(key, Fed { host: Arc::downgrade(&host), layout: layout.clone(), footprints: Vec::new() })
            });
            Some(layout)
        });
        let Some(layout) = layout else {
            lost(Loss::NoLayout, || format!("the title's texture at {address:#x}: an event of it is not uploaded"));
            add(counts.left + kind, 1);
            continue;
        };
        if from >= layout.desc.mips {
            add(counts.left + kind, 1);
            continue;
        }
        let (first, runs) = match runs(&layout, from) {
            Some(r) => (from, r),
            None => (0, vec![(0, layout.size)]),
        };
        let cached = with_objects(|o| {
            o.fed.get(&key).and_then(|f| f.footprints.iter().find(|(at, _)| *at == first).map(|(_, f)| f.clone()))
        });
        let footprints = cached.or_else(|| {
            let desc = crate::backend::backend()?.image_desc(host.image);
            let f = Arc::new(footprints(&desc, first, 0)?);
            with_objects(|o| {
                if let Some(fed) = o.fed.get_mut(&key) {
                    fed.footprints.push((first, f.clone()));
                }
            });
            Some(f)
        });
        let Some(footprints) = footprints else {
            lost(Loss::NotDescribed, || format!("the title's texture at {address:#x}: no footprints for its event"));
            add(counts.left + kind, 1);
            continue;
        };
        jobs.push((t.resource, guard, kind, host, layout, footprints, runs));
    }
    if jobs.is_empty() {
        stated(address, fill, from);
        return 0;
    }
    let size = jobs.iter().map(|(_, _, _, _, layout, _, _)| layout.size as usize).max().unwrap_or(0);
    let runs = union(jobs.iter().flat_map(|(.., runs)| runs.iter().copied()).collect());
    let mut hash = None;
    let mut fed = Vec::with_capacity(jobs.len());
    let unread: Vec<usize> =
        jobs.iter().map(|(_, _, kind, host, ..)| if host.fed() { EVENT_LOST } else { counts.left + kind }).collect();
    let read = with_runs(address, size, &runs, Reader::Object, |tiled| {
        if check_on() {
            hash = Some(hash_runs(tiled, &runs));
        }
        for (resource, guard, kind, host, layout, f, _) in jobs {
            let tiled = &tiled[..layout.size as usize];
            let retiled = crate::retile::prepare_parts(&layout, tiled, f.total, &f.parts);
            let mut retile = None;
            let (buffer, offset) = match retiled {
                Some(r) => {
                    retile = Some(r.job);
                    (r.buffer, r.at)
                }
                None => {
                    let Some((buffer, offset, data)) = cut_upload(f.total) else {
                        add(if host.fed() { EVENT_LOST } else { counts.left + kind }, 1);
                        lost(Loss::EventLost, || format!("the title's texture at {address:#x}: no upload memory for {} bytes", f.total));
                        continue;
                    };
                    if !crate::texture::detile_into(&layout, tiled, data, &f.parts) {
                        add(NOT_DETILED, 1);
                        lost(Loss::EventLost, || format!("the title's texture at {address:#x}: its bytes could not be detiled"));
                        if host.fed() {
                            add(EVENT_LOST, 1);
                        }
                        continue;
                    }
                    (buffer, offset)
                }
            };
            let copies = f
                .parts
                .iter()
                .zip(&f.subresources)
                .map(|(p, &sub)| {
                    let mut footprint = p.footprint;
                    footprint.offset += offset;
                    (sub, footprint)
                })
                .collect();
            add(counts.textures + kind, 1);
            add(counts.bytes + kind, f.total);
            with_queue(|q| q.objects.push(ObjectUpload {
                host: host.clone(),
                placed: guard.clone(),
                buffer,
                copies,
                retile,
            }));
            fed.push((resource, guard, host));
        }
    });
    // Memory committed or discarded that could not be read: no host copy is fed made-up zeros.
    let Some(((), _missing)) = read else {
        lost_n(Loss::EventLost, unread.len() as u64, || format!("the title's textures at {address:#x}: their bytes could not be read"));
        for counter in unread {
            add(counter, 1);
        }
        stated(address, fill, from);
        return 0;
    };
    let uploaded = fed.len();
    if uploaded == 0 {
        stated(address, fill, from);
        return 0;
    }
    for (_resource, _guard, host) in fed {
        if !host.feed() {
            ANY_FED.store(true, Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        {
            let frame = crate::frame::current();
            with_objects(|o| {
                if let Some(s) = o.seen.get_mut(&(_resource as usize)) {
                    s.fills += 1;
                    s.filled = frame;
                    s.missing = _missing;
                }
            });
        }
    }
    let frame = crate::frame::current();
    with_objects(|o| {
        let p = o.filled.entry(address).or_default();
        p.fill = fill;
        p.told |= !matches!(fill, Fill::Made);
        p.from = from;
        p.runs = runs;
        p.events += 1;
        p.size = size;
        p.hash = hash;
        p.frame = frame;
        p.checked = 0;
    });
    uploaded
}

/// Whether an event of the title's has said the memory of texture object
/// `resource` written ([`Filled`] `told`): a host copy made from here on is
/// filled from it ([`object_made`]).
pub(crate) fn object_told(resource: crate::object::This) -> bool {
    crate::resource::texture_memory(resource)
        .is_some_and(|(memory, _)| with_objects(|o| o.filled.get(&(memory as u64)).is_some_and(|p| p.told)))
}

/// An event of the title's (`fill`, from level `from`) said the memory at
/// `address` written and no texture there was uploaded (none has a host
/// copy yet, or none could take it). The statement stands whoever heard it:
/// a host copy made from here on is filled from this memory at its making
/// ([`object_made`]), as after an event that uploaded. A texture the title
/// makes, locks, fills and unlocks before its first use is such a one.
/// Nothing is read, so the check has no hash of this event.
pub(super) fn stated(address: u64, fill: Fill, from: u32) {
    if matches!(fill, Fill::Made) {
        return;
    }
    let frame = crate::frame::current();
    with_objects(|o| {
        let p = o.filled.entry(address).or_default();
        p.fill = fill;
        p.told = true;
        p.from = from;
        p.runs.clear();
        p.events += 1;
        p.size = 0;
        p.hash = None;
        p.frame = frame;
        p.checked = 0;
    });
}

/// The video player wrote back the set `set` of `player`
/// (`tex_bink_writeback_frame_planes` 0x14532F140, at the end of
/// `tex_bink_decode_frame` after the decode was waited for): `planes` are
/// its present planes, (index in the set, pointer in window A). Each plane
/// is read whole at its window-B address, where the title created its
/// texture, and detiled into upload memory for every title texture there
/// that has a host copy (the title's own object, and the textures placed
/// views of its memory show); the copies go ahead of the next submission's
/// lists ([`take_objects`]). No event is skipped as a repeat.
pub fn video_written(windows: crate::streamed::Windows, player: usize, set: u32, planes: &[(u32, usize)]) {
    let _zone = vesuvite_tracy::zone!("texture events: video planes written back");
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    add(VIDEO_WRITEBACKS, 1);
    if with_objects(|o| o.last_set.insert(player, set)) == Some(set) {
        add(VIDEO_SAME_SET, 1);
    }
    for &(plane, at) in planes {
        let address = windows.bound(at) as u64;
        video_plane(address, at, plane, set);
    }
    #[cfg(feature = "diagnostics")]
    add(VIDEO_US, began.elapsed().as_micros() as u64);
}

/// One plane of [`video_written`], at window-B `address` (window-A `at`).
pub(super) fn video_plane(address: u64, at: usize, plane: u32, set: u32) {
    let found = crate::resource::textures_at_held(address);
    if found.is_empty() {
        add(VIDEO_NO_TEXTURE, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            tracing::warn!(
                window_b = format_args!("{address:#x}"),
                window_a = format_args!("{at:#x}"),
                plane,
                set,
                object_at_window_a = !crate::resource::textures_at(at as u64).is_empty(),
                "texture events: a video plane written back with no texture the title fills at its address"
            );
        }
        return;
    }
    if feed_held(address, found, Fill::Video { plane, set }, &VIDEO_COUNTS, 0) > 0 {
        add(VIDEO_PLANES, 1);
    }
}

/// Whether `resource`'s host copy gets its contents at the title's events
/// (it is fed: [`feed`]), asked at a use (`crate::texture::used`).
/// Counted, and with the check its memory is compared, once a frame, with
/// its hash at the address's last event.
#[cfg(feature = "diagnostics")]
pub(crate) fn serves(resource: crate::object::This) -> bool {
    if !ANY_FED.load(Relaxed) || !crate::resource::host_copy_made(resource).is_some_and(|h| h.fed()) {
        return false;
    }
    add(SERVED, 1);
    if check_on() {
        fed_check(resource);
    }
    true
}

#[cfg(test)]
mod placed_upload_tests {
    use super::*;

    fn placed_texture_words() -> [u32; 14] {
        let mut words = [0u32; 14];
        words[0] = 3;
        words[2] = 0x1_0000;
        words[4] = 64;
        words[6] = 64;
        words[7] = 1 | (1 << 16);
        words[8] = 28;
        words[9] = 1;
        words
    }

    struct ArenaGuard(Option<Arena>, #[allow(dead_code)] Vec<u8>);

    impl Drop for ArenaGuard {
        fn drop(&mut self) {
            with_queue(|q| {
                q.arena = self.0.take();
            });
        }
    }

    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn feed_held_preserves_placed_ref_across_eviction_and_flight_retain() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let words = placed_texture_words();
        let bytes = crate::resource::placed_bytes(&words).expect("placed bytes");
        let mut tiled = vec![0x5Au8; (bytes as usize).max(64 * 64 * 4)];
        let address = tiled.as_mut_ptr() as u64;

        let mut arena_mem = vec![0u8; ARENA as usize];
        let arena_ptr = arena_mem.as_mut_ptr();
        let prev_arena = with_queue(|q| {
            q.arena.replace(Arena {
                buffer: crate::host::OwnedBuffer::new(vesuvite_gpu_abi::BufferId::from_parts(0x7501, 1)),
                data: arena_ptr,
                used: 0,
            })
        });
        let _arena_guard = ArenaGuard(prev_arena, arena_mem);

        let guard = crate::resource::texture_at(address, &words).expect("placed texture");
        crate::resource::test_mark_evented(guard.this());
        let (_, desc) = crate::resource::texture_memory(guard.this()).expect("texture memory");
        let layout = crate::resource::texture_layout(&desc)
            .expect("texture layout")
            .planes
            .into_iter()
            .next()
            .expect("plane 0")
            .layout;
        assert!(tiled.len() >= layout.size as usize);
        let host_holder = crate::resource::test_hosted_texture(
            address,
            &words,
            vesuvite_gpu_abi::ImageId::from_parts(0x7502, 1),
        );
        let host = crate::resource::host_copy_made(host_holder.this()).expect("host copy");
        let fp = Arc::new(Footprints {
            parts: vec![crate::texture::Part {
                mip: 0,
                slice: 0,
                footprint: HostFootprint {
                    offset: 0,
                    footprint: vesuvite_gpu_abi::SubresourceFootprint {
                        format: vesuvite_gpu_abi::DxgiFormat(28),
                        width: 64,
                        height: 64,
                        depth: 1,
                        row_pitch: 64 * 4,
                    },
                },
                rows: 64,
            }],
            subresources: vec![0],
            total: 64 * 64 * 4,
        });
        with_objects(|o| {
            o.fed.insert(
                guard.this() as usize,
                Fed { host: Arc::downgrade(&host), layout: layout.clone(), footprints: vec![(0, fp)] },
            );
        });

        let entry = crate::resource::AtAddress {
            resource: guard.this(),
            placed: true,
            desc,
            host: Some(host.clone()),
        };
        let uploaded = feed_held(address, vec![(entry, Some(guard.clone()))], Fill::Unmap, &UNMAP_COUNTS, 0);
        assert_eq!(uploaded, 1);

        assert_eq!(crate::resource::evict_placed(address, address + bytes), 1);
        crate::frame::reap();
        assert_eq!(
            Arc::strong_count(guard.as_arc()),
            2,
            "queued ObjectUpload must keep the exact evicted Placed alive"
        );

        let queued: Vec<ObjectUpload> = with_queue(|q| {
            let mut mine = Vec::new();
            let mut rest = Vec::new();
            for u in q.objects.drain(..) {
                if Arc::ptr_eq(&u.host, &host) {
                    mine.push(u);
                } else {
                    rest.push(u);
                }
            }
            q.objects = rest;
            mine
        });
        assert_eq!(queued.len(), 1);
        let queued_placed = queued[0].placed.as_ref().expect("ObjectUpload owns PlacedRef");
        assert!(Arc::ptr_eq(queued_placed.as_arc(), guard.as_arc()));

        let mut retain = vesuvite_gpu_abi::RecordingRetain::new();
        retain.retain_owned(queued);
        let flight = retain.flight_ref();
        retain.reset();
        crate::frame::reap();
        assert_eq!(
            Arc::strong_count(guard.as_arc()),
            2,
            "FlightRef must keep ObjectUpload and its PlacedRef alive until GPU completion"
        );

        drop(flight);
        assert_eq!(
            Arc::strong_count(guard.as_arc()),
            1,
            "PlacedRef drops once the side-list FlightRef completes"
        );
        with_objects(|o| {
            o.fed.remove(&(guard.this() as usize));
            o.filled.remove(&address);
        });
        drop(tiled);
    }

    #[test]
    fn feed_held_made_requires_placed_ref() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let words = placed_texture_words();
        let bytes = crate::resource::placed_bytes(&words).expect("placed bytes");
        let mut tiled = vec![0x5Au8; (bytes as usize).max(64 * 64 * 4)];
        let address = tiled.as_mut_ptr() as u64;

        let mut arena_mem = vec![0u8; ARENA as usize];
        let arena_ptr = arena_mem.as_mut_ptr();
        let prev_arena = with_queue(|q| {
            q.arena.replace(Arena {
                buffer: crate::host::OwnedBuffer::new(vesuvite_gpu_abi::BufferId::from_parts(0x7503, 1)),
                data: arena_ptr,
                used: 0,
            })
        });
        let _arena_guard = ArenaGuard(prev_arena, arena_mem);

        let guard = crate::resource::texture_at(address, &words).expect("placed texture");
        crate::resource::test_mark_evented(guard.this());
        let (_, desc) = crate::resource::texture_memory(guard.this()).expect("texture memory");
        let layout = crate::resource::texture_layout(&desc)
            .expect("texture layout")
            .planes
            .into_iter()
            .next()
            .expect("plane 0")
            .layout;
        assert!(tiled.len() >= layout.size as usize);
        let host_holder = crate::resource::test_hosted_texture(
            address,
            &words,
            vesuvite_gpu_abi::ImageId::from_parts(0x7504, 1),
        );
        let host = crate::resource::host_copy_made(host_holder.this()).expect("host copy");
        let fp = Arc::new(Footprints {
            parts: vec![crate::texture::Part {
                mip: 0,
                slice: 0,
                footprint: HostFootprint {
                    offset: 0,
                    footprint: vesuvite_gpu_abi::SubresourceFootprint {
                        format: vesuvite_gpu_abi::DxgiFormat(28),
                        width: 64,
                        height: 64,
                        depth: 1,
                        row_pitch: 64 * 4,
                    },
                },
                rows: 64,
            }],
            subresources: vec![0],
            total: 64 * 64 * 4,
        });
        with_objects(|o| {
            o.fed.insert(
                guard.this() as usize,
                Fed { host: Arc::downgrade(&host), layout: layout.clone(), footprints: vec![(0, fp)] },
            );
        });

        #[cfg(feature = "diagnostics")]
        let left_before = FRAME[MADE_LEFT].load(Relaxed);
        let missing_guard = crate::resource::AtAddress {
            resource: guard.this(),
            placed: true,
            desc,
            host: Some(host.clone()),
        };
        let skipped = feed_held(address, vec![(missing_guard, None)], Fill::Made, &MADE_COUNTS, 0);
        assert_eq!(skipped, 0, "Fill::Made must skip placed entry without PlacedRef");
        #[cfg(feature = "diagnostics")]
        assert_eq!(FRAME[MADE_LEFT].load(Relaxed), left_before + 1);
        assert!(
            !with_queue(|q| q.objects.iter().any(|u| Arc::ptr_eq(&u.host, &host))),
            "Fill::Made must never queue a placed ObjectUpload with placed: None"
        );

        let with_guard = crate::resource::AtAddress {
            resource: guard.this(),
            placed: true,
            desc,
            host: Some(host.clone()),
        };
        let uploaded = feed_held(address, vec![(with_guard, Some(guard.clone()))], Fill::Made, &MADE_COUNTS, 0);
        assert_eq!(uploaded, 1, "Fill::Made must queue placed entry when PlacedRef is supplied");

        let queued: Vec<ObjectUpload> = with_queue(|q| {
            let mut mine = Vec::new();
            let mut rest = Vec::new();
            for u in q.objects.drain(..) {
                if Arc::ptr_eq(&u.host, &host) {
                    mine.push(u);
                } else {
                    rest.push(u);
                }
            }
            q.objects = rest;
            mine
        });
        assert_eq!(queued.len(), 1);
        let queued_placed = queued[0].placed.as_ref().expect("Fill::Made ObjectUpload owns PlacedRef");
        assert!(Arc::ptr_eq(queued_placed.as_arc(), guard.as_arc()));

        drop(queued);
        assert_eq!(crate::resource::evict_placed(address, address + bytes), 1);
        crate::frame::reap();
        with_objects(|o| {
            o.fed.remove(&(guard.this() as usize));
            o.filled.remove(&address);
        });
        drop(tiled);
    }
}
