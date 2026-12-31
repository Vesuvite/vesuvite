use super::*;

/// A complete walk's total.
fn walk(reservations: &mut BTreeMap<usize, usize>) -> usize {
    committed_private(reservations).expect("a complete walk")
}

/// A query that fails partway gives no total, and the reservation is
/// kept to be walked again; one that answers every region gives one.
#[test]
fn title_memory_walk_with_a_failed_query_gives_no_total() {
    const BASE: usize = 0x10_0000_0000;
    let region = |at: usize, size: usize| RegionInfo {
        base_address: at,
        allocation_base: BASE,
        region_size: size,
        state: MEM_COMMIT,
        mem_type: MEM_PRIVATE,
    };
    let mut reservations = BTreeMap::from([(BASE, 4 * MIB)]);
    // The first 1 MiB answered, then nothing.
    let mut asked = 0;
    let total = committed_private_with(&mut reservations, |at| {
        asked += 1;
        (at == BASE).then(|| region(at, MIB))
    });
    assert_eq!(total, None, "a partial total is not given");
    assert_eq!(asked, 2);
    assert!(reservations.contains_key(&BASE), "kept, to be walked again");
    // A region of no size is no answer either.
    let total = committed_private_with(&mut reservations, |at| Some(region(at, if at == BASE { MIB } else { 0 })));
    assert_eq!(total, None);
    // Every region answered: the whole.
    let total = committed_private_with(&mut reservations, |at| Some(region(at, MIB)));
    assert_eq!(total, Some(4 * MIB));
}

/// A reservation counts what is committed of it.
#[test]
fn title_memory_counts_committed_pages_of_its_reservations() {
    const SIZE: usize = 4 * MIB;
    // SAFETY: a fresh reservation of our own.
    let base = unsafe { crate::os::mem::virtual_alloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
    assert_ne!(base, 0);
    let mut reservations = BTreeMap::from([(base, SIZE)]);
    assert_eq!(walk(&mut reservations), 0, "reserved only");
    // Two separate committed ranges: 64 KiB at the start, 1 MiB at 2 MiB.
    for (at, len) in [(base, 64 << 10), (base + 2 * MIB, MIB)] {
        // SAFETY: inside the reservation.
        assert!(!unsafe { crate::os::mem::virtual_alloc(at as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }.is_null());
    }
    assert_eq!(walk(&mut reservations), (64 << 10) + MIB);
    assert_eq!(reservations.len(), 1);
    // SAFETY: our reservation, released whole.
    assert!(unsafe { crate::os::mem::virtual_free(base as *mut c_void, 0, MEM_RELEASE) });
}

/// A reservation whose base was reused by a smaller allocation, with
/// another allocation right after it, is forgotten: the walk never
/// counts memory of another allocation. (Told by a fake query, so no
/// test depends on the system giving an address back.)
#[test]
fn title_memory_forgets_a_reservation_whose_base_is_reused_smaller() {
    const BASE: usize = 0x11_0000_0000;
    const SIZE: usize = 4 * MIB;
    const SMALL: usize = 64 << 10;
    let mut reservations = BTreeMap::from([(BASE, SIZE)]);
    // At the base, a committed 64 KiB allocation of its own base; after
    // it, another allocation's.
    let total = committed_private_with(&mut reservations, |at| {
        Some(RegionInfo {
            base_address: at,
            allocation_base: if at < BASE + SMALL { BASE } else { BASE + SMALL },
            region_size: SMALL,
            state: MEM_COMMIT,
            mem_type: MEM_PRIVATE,
        })
    });
    assert_eq!(total, Some(0), "nothing of another allocation is counted");
    assert!(reservations.is_empty(), "the stale reservation is forgotten");
}

/// A reservation the title releases is counted until then and forgotten
/// at the release, so a later allocation of exactly the same base and
/// size (which the walk alone could not tell apart) is never counted.
#[test]
fn title_memory_forgets_a_reservation_at_its_release() {
    const SIZE: usize = 4 * MIB;
    // SAFETY: a fresh reservation of our own, committed in full.
    let base = unsafe { crate::os::mem::virtual_alloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    assert_ne!(base, 0);
    record_reservation(base, SIZE);
    assert_eq!(walk(&mut BTreeMap::from([(base, SIZE)])), SIZE, "counted before the release");
    assert_ne!(title_virtual_free(base as *mut c_void, 0, MEM_RELEASE), 0);
    assert!(!reservations().contains_key(&base), "forgotten at the release");
}

/// A release forgets only the entry it found: one recorded at the same
/// base by another thread between the release and the forgetting stays.
/// A failed release forgets nothing.
#[test]
fn a_release_forgets_only_the_reservation_it_released() {
    const SIZE: usize = 4 * MIB;
    // Addresses no test allocates; `free` stands in for the host.
    let (raced, plain, failed) = (0x7d_0000_0000, 0x7d_1000_0000, 0x7d_2000_0000);
    record_reservation(raced, SIZE);
    let first = reservations()[&raced];
    assert!(release_reservation(raced, || {
        record_reservation(raced, SIZE);
        true
    }));
    let after = reservations().get(&raced).copied();
    assert!(after.is_some_and(|r| r != first), "the new reservation stays: {after:?}");
    record_reservation(plain, SIZE);
    assert!(release_reservation(plain, || true));
    assert!(!reservations().contains_key(&plain));
    record_reservation(failed, SIZE);
    assert!(!release_reservation(failed, || false));
    assert!(reservations().contains_key(&failed), "not released, not forgotten");
    reservations().retain(|&at, _| at != raced && at != failed);
}

/// `VSV_TITLE_MEMORY` and what the title is told.
#[test]
fn the_title_is_told_its_own_memory_only_when_asked_and_known() {
    assert_eq!(title_mode(None), Some(false));
    assert_eq!(title_mode(Some("process")), Some(false));
    assert_eq!(title_mode(Some(" Title ")), Some(true));
    for unknown in ["1", "on", "titel"] {
        assert_eq!(title_mode(Some(unknown)), None, "{unknown}");
    }
    assert_eq!(told(Some(5), 9, true), 5);
    assert_eq!(told(Some(5), 9, false), 9);
    assert_eq!(told(None, 9, true), 9, "no figure yet: the process'");
}

/// The release hook serves the title's `VirtualFree` from kernel32, kernelbase and the memory API set, and is always listed.
#[test]
fn the_release_hook_is_always_listed() {
    let hook = release_module();
    assert_eq!(hook.dlls, ["kernel32.dll", "kernelbase.dll", "api-ms-win-core-memory-*"]);
    assert_eq!(hook.exports[0].address, title_virtual_free as *const () as usize);
    assert!(super::super::all().iter().any(|m| m.name == hook.name));
}

/// A reservation of four regions at `BASE`, the second and fourth committed, and one region of another allocation after it.
fn four_regions(at: usize) -> Option<RegionInfo> {
    const BASE: usize = 0x7d_0000_0000;
    let region = |index: usize, state, allocation_base| RegionInfo {
        base_address: BASE + index * MIB,
        allocation_base,
        region_size: MIB,
        state,
        mem_type: MEM_PRIVATE,
    };
    let index = at.checked_sub(BASE)? / MIB;
    match index {
        0 | 2 => Some(region(index, MEM_RESERVE, BASE)),
        1 | 3 => Some(region(index, MEM_COMMIT, BASE)),
        4 => Some(region(index, MEM_COMMIT, BASE + 64 * MIB)),
        _ => None,
    }
}

/// What the layer is told of a `VirtualFree`: the whole reservation for a release, the pages for a decommit, nothing for a placeholder split or join.
#[test]
fn title_virtual_free_reports_the_whole_released_reservation() {
    const BASE: usize = 0x7d_0000_0000;
    const DECOMMIT: u32 = 0x4000;
    let told = |address, size, kind| {
        freed_extent(address, size, kind, four_regions).into_iter().collect::<Vec<_>>()
    };
    assert_eq!(told(BASE, 0, MEM_RELEASE), [(BASE, 4 * MIB)], "up to the region of another allocation");
    assert_eq!(told(BASE, 0, DECOMMIT), [(BASE, 4 * MIB)], "a decommit of size 0 is the whole reservation");
    assert_eq!(
        told(BASE + 0x1234, 0x2000, DECOMMIT),
        [(BASE + 0x1000, 0x3000)],
        "a decommit is the pages it touches"
    );
    assert!(told(BASE, 0x1000, MEM_RELEASE | 0x2).is_empty(), "a placeholder split holds no content");
    assert!(told(BASE, 0, MEM_RELEASE | 0x1).is_empty(), "a placeholder join holds no content");
    assert!(told(BASE, 0, 0).is_empty(), "no release, no decommit");
    assert!(told(BASE + 5 * MIB, 0, MEM_RELEASE).is_empty(), "no region there");
    assert!(told(BASE + MIB, 0, MEM_RELEASE).is_empty(), "not the base of the reservation");
}

/// `XMemFreeDefault` tells the layer the block it frees: the reservation of a 32-bit one, the bytes after the header of another.
#[test]
fn xmem_free_default_reports_the_block() {
    const SIZE: usize = 4 * MIB;
    let block = XMemAllocDefault(SIZE, ALLOC_32BIT);
    assert!(!block.is_null());
    let mut told = Vec::new();
    free_default_with(block, ALLOC_32BIT, |at, len| told.push((at, len)));
    assert_eq!(told.len(), 1);
    assert_eq!(told[0].0, block as usize);
    assert!(told[0].1 >= SIZE, "the whole reservation: {:#x}", told[0].1);

    let heap = XMemAllocDefault(5000, 0);
    assert!(!heap.is_null());
    // SAFETY: the header of the block `XMemAllocDefault` made.
    let [size, align] = unsafe { heap.cast::<u8>().sub(HEADER).cast::<[usize; 2]>().read() };
    let mut told = Vec::new();
    free_default_with(heap, 0, |at, len| told.push((at, len)));
    assert_eq!(told, [(heap as usize, size - align)]);
    assert!(size - align >= 5000);
    free_default_with(std::ptr::null_mut(), 0, |_, _| panic!("no block, nothing to tell"));
}

/// The walk of a copy forgets a reservation found released, but not a
/// new one recorded at the same base meanwhile (another number).
#[test]
fn title_memory_walk_forgets_released_but_keeps_one_recorded_since() {
    const SIZE: usize = 4 * MIB;
    // An address no test allocates; the walk is told it is free.
    let base = 0x7e_0000_0000;
    record_reservation(base, SIZE);
    let first = reservations()[&base];
    // The walk's copy, and its finding: released.
    let recorded = [(base, first)];
    let mut walked = BTreeMap::from([(base, SIZE)]);
    let free = |at: usize| {
        Some(RegionInfo {
            base_address: at,
            region_size: SIZE,
            state: MEM_FREE,
            ..Default::default()
        })
    };
    assert_eq!(committed_private_with(&mut walked, free), Some(0));
    assert!(walked.is_empty(), "found released");
    // Meanwhile the title made it again.
    record_reservation(base, SIZE);
    let second = reservations()[&base];
    assert_ne!(first, second);
    forget_walked_out(&recorded, &walked);
    assert_eq!(reservations().get(&base), Some(&second), "the newer one stays");
    // Without one made since, the released one is forgotten.
    forget_walked_out(&[(base, second)], &walked);
    assert!(!reservations().contains_key(&base));
}

/// Physical pages count from their allocation to their release, a page
/// at a time, and a page released twice counts once.
#[test]
fn title_memory_counts_physical_pages_while_they_are_held() {
    let _guard = PHYSICAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let before = PHYSICAL_BYTES.load(Ordering::Relaxed);
    let mut count = 3usize;
    let mut pages = [0usize; 3];
    assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);
    assert_eq!(count, 3);
    assert_eq!(PHYSICAL_BYTES.load(Ordering::Relaxed), before + 3 * PAGE);
    assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    assert_eq!(PHYSICAL_BYTES.load(Ordering::Relaxed), before + PAGE);
    // The first again (already released) and the last: only the last counts.
    let again = [pages[0], pages[2]];
    assert_eq!(XMemFreePhysicalPages(2, again.as_ptr()), 1);
    assert_eq!(PHYSICAL_BYTES.load(Ordering::Relaxed), before);
    // A failed allocation counts nothing.
    let mut none = 0usize;
    assert_eq!(XMemAllocatePhysicalPages(0, &mut none, pages.as_mut_ptr()), 0);
    assert_eq!(PHYSICAL_BYTES.load(Ordering::Relaxed), before);
}

/// `XMemAllocDefault` blocks count while they live.
#[test]
fn title_memory_counts_default_allocator_blocks() {
    let before = HEAP_BYTES.load(Ordering::Relaxed);
    let block = XMemAllocDefault(1000, 0);
    assert!(!block.is_null());
    assert!(HEAP_BYTES.load(Ordering::Relaxed) >= before + 1000);
    XMemFreeDefault(block, 0);
    assert_eq!(HEAP_BYTES.load(Ordering::Relaxed), before);
}

pub(super) static HELD_RUN_TEST_LOCK: Mutex<()> = Mutex::new(());
static CUSHION_TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(target_os = "linux")]
fn read_byte_linux(addr: usize) -> Option<u8> {
    let mut byte = 0u8;
    let local = libc::iovec {
        iov_base: (&raw mut byte).cast::<c_void>(),
        iov_len: 1,
    };
    let remote = libc::iovec {
        iov_base: addr as *mut c_void,
        iov_len: 1,
    };
    let n = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
    (n == 1).then_some(byte)
}

#[test]
fn guest_free_retires_once() {
    let size = 4 * HOST_PAGE;
    let base = unsafe { crate::os::mem::virtual_alloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    assert_ne!(base, 0);
    let (ok, retires) = record_retires(|| title_virtual_free(base as *mut c_void, 2 * HOST_PAGE, FREE_DECOMMIT));
    assert_ne!(ok, 0);
    assert_eq!(retires, [(base, 2 * HOST_PAGE)]);
    let (ok, retires) = record_retires(|| title_virtual_free(base as *mut c_void, 0, MEM_RELEASE));
    assert_ne!(ok, 0);
    assert_eq!(retires, [(base, size)]);

    let block32 = XMemAllocDefault(64 * 1024, ALLOC_32BIT);
    assert!(!block32.is_null());
    let ((), retires) = record_retires(|| XMemFreeDefault(block32, ALLOC_32BIT));
    assert_eq!(retires.len(), 1);
    assert_eq!(retires[0].0, block32 as usize);
    assert!(retires[0].1 >= 64 * 1024);

    let heap = XMemAllocDefault(5000, 0);
    assert!(!heap.is_null());
    let [hsize, halign] = unsafe { heap.cast::<u8>().sub(HEADER).cast::<[usize; 2]>().read() };
    let ((), retires) = record_retires(|| XMemFreeDefault(heap, 0));
    assert_eq!(retires, [(heap as usize, hsize - halign)]);

    let _cushion_guard = CUSHION_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cushion_size = 64 * 1024;
    let cushion = unsafe { crate::os::mem::virtual_alloc(std::ptr::null(), cushion_size, MEM_RESERVE, PAGE_NOACCESS) } as usize;
    assert_ne!(cushion, 0);
    let prev = LOW4G_CUSHION.lock().unwrap_or_else(|e| e.into_inner()).replace(cushion);
    let (released, retires) = record_retires(release_low4g_cushion);
    if let Some(prev_at) = prev {
        *LOW4G_CUSHION.lock().unwrap_or_else(|e| e.into_inner()) = Some(prev_at);
    }
    assert!(released);
    assert_eq!(retires, [(cushion, cushion_size)]);
}

#[test]
fn release_low4g_cushion_failure_restores_slot_and_error() {
    let _cushion_guard = CUSHION_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let size = 2 * HOST_PAGE;
    let base = unsafe { crate::os::mem::virtual_alloc(std::ptr::null(), size, MEM_RESERVE, PAGE_NOACCESS) } as usize;
    assert_ne!(base, 0);
    let bad = base + HOST_PAGE;
    let prev = LOW4G_CUSHION.lock().unwrap_or_else(|e| e.into_inner()).replace(bad);
    crate::os::sys::set_last_error(8);
    let (released, retires) = record_retires(release_low4g_cushion);
    let slot_after = *LOW4G_CUSHION.lock().unwrap_or_else(|e| e.into_inner());
    let err_after = crate::os::sys::get_last_error();
    *LOW4G_CUSHION.lock().unwrap_or_else(|e| e.into_inner()) = prev;
    assert!(!released);
    assert!(retires.is_empty());
    assert_eq!(slot_after, Some(bad));
    assert_eq!(err_after, 8);
    assert!(guest_free(base, 0, MEM_RELEASE));
}

#[test]
fn guest_free_failure_no_retire() {
    let size = 4 * HOST_PAGE;
    let base = unsafe { crate::os::mem::virtual_alloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    assert_ne!(base, 0);

    let cases = [
        (0usize, 0usize, MEM_RELEASE, ERROR_INVALID_PARAMETER),
        (base, HOST_PAGE, MEM_RELEASE, ERROR_INVALID_PARAMETER),
        (base + HOST_PAGE, 0, MEM_RELEASE, ERROR_INVALID_ADDRESS),
        (base + HOST_PAGE, 0, FREE_DECOMMIT, ERROR_INVALID_ADDRESS),
        (base, 0, MEM_RELEASE | FREE_DECOMMIT, ERROR_INVALID_PARAMETER),
    ];
    for (addr, sz, kind, expected_err) in cases {
        crate::os::sys::set_last_error(0);
        let (ok, retires) = record_retires(|| guest_free(addr, sz, kind));
        assert!(!ok, "expected failure for addr={addr:#x} size={sz:#x} kind={kind:#x}");
        assert!(retires.is_empty(), "failed free must not retire");
        assert_eq!(crate::os::sys::get_last_error(), expected_err);
    }

    assert!(guest_free(base, 0, MEM_RELEASE));
}

#[test]
fn reclaim_waits_for_held_run() {
    let _guard = HELD_RUN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let size = 4 * HOST_PAGE;
    let base = unsafe { crate::os::mem::virtual_alloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    assert_ne!(base, 0);
    unsafe { (base as *mut u8).write_volatile(0x5A) };

    let _run = vesuvite_gpu::titlepages::register(base, base + size, vesuvite_gpu::titlepages::Held::HostImport, Box::new(()))
        .ok().expect("register held run");
    let pin = vesuvite_gpu::pin_reclaim_epoch_for_test();

    let (ok, retires) = record_retires(|| guest_free(base, size, FREE_DECOMMIT));
    assert!(ok);
    assert_eq!(retires, [(base, size)]);
    assert!(vesuvite_gpu::titlepages::holds(base, base + size));
    #[cfg(target_os = "linux")]
    assert_eq!(read_byte_linux(base), Some(0x5A), "pages stay readable while GPU run is held");
    #[cfg(windows)]
    {
        assert_eq!(query_region(base).map(|r| r.state), Some(MEM_COMMIT));
        assert_eq!(unsafe { (base as *const u8).read_volatile() }, 0x5A);
    }

    pin.release();
    assert!(!vesuvite_gpu::titlepages::holds(base, base + size));
    #[cfg(target_os = "linux")]
    assert_eq!(read_byte_linux(base), None, "pages are reclaimed once unheld");
    #[cfg(windows)]
    assert_eq!(query_region(base).map(|r| r.state), Some(MEM_RESERVE));

    assert!(guest_free(base, 0, MEM_RELEASE));
}

#[test]
fn win_free_book_carve_and_validation_rules() {
    const BASE: usize = 0x7d_0000_0000;
    let mut book = WinFreeBook::new();
    let g1 = book.insert_retiring(BASE, BASE + 4 * HOST_PAGE, WinPendingKind::Decommit);
    assert!(book.has_overlapping_retiring(BASE + HOST_PAGE, BASE + 2 * HOST_PAGE));
    assert!(!book.has_overlapping_release(BASE, BASE + 4 * HOST_PAGE));
    book.mark_retired(BASE, BASE + 4 * HOST_PAGE, g1);
    assert!(!book.has_overlapping_retiring(BASE, BASE + 4 * HOST_PAGE));

    book.carve_decommits(BASE + HOST_PAGE, BASE + 2 * HOST_PAGE);
    let segs = book.take_generation(BASE, BASE + 4 * HOST_PAGE, g1);
    assert_eq!(
        segs,
        [
            (BASE, BASE + HOST_PAGE, WinPendingKind::Decommit),
            (BASE + 2 * HOST_PAGE, BASE + 4 * HOST_PAGE, WinPendingKind::Decommit),
        ]
    );

    let g2 = book.insert_retiring(BASE, BASE + 4 * HOST_PAGE, WinPendingKind::Release);
    book.mark_retired(BASE, BASE + 4 * HOST_PAGE, g2);
    assert!(book.has_overlapping_release(BASE + HOST_PAGE, BASE + 2 * HOST_PAGE));
    book.carve_decommits(BASE + HOST_PAGE, BASE + 2 * HOST_PAGE);
    assert_eq!(
        book.take_generation(BASE, BASE + 4 * HOST_PAGE, g2),
        [(BASE, BASE + 4 * HOST_PAGE, WinPendingKind::Release)]
    );

    assert_eq!(validate_win_free(BASE, 0, MEM_RELEASE, four_regions), Ok((BASE, BASE + 4 * MIB, WinPendingKind::Release)));
    assert_eq!(validate_win_free(BASE, HOST_PAGE, MEM_RELEASE, four_regions), Err(ERROR_INVALID_PARAMETER));
    assert_eq!(validate_win_free(BASE + MIB, 0, MEM_RELEASE, four_regions), Err(ERROR_INVALID_ADDRESS));
    assert_eq!(validate_win_free(BASE, 0, FREE_DECOMMIT, four_regions), Ok((BASE, BASE + 4 * MIB, WinPendingKind::Decommit)));
    assert_eq!(validate_win_free(BASE + MIB, 0, FREE_DECOMMIT, four_regions), Err(ERROR_INVALID_ADDRESS));
    assert_eq!(
        validate_win_free(BASE + 0x1234, 0x2000, FREE_DECOMMIT, four_regions),
        Ok((BASE + 0x1000, BASE + 0x4000, WinPendingKind::Decommit))
    );
    assert_eq!(
        validate_win_free(BASE + 4 * MIB - HOST_PAGE, 2 * HOST_PAGE, FREE_DECOMMIT, four_regions),
        Err(ERROR_INVALID_ADDRESS)
    );
    assert_eq!(validate_win_free(BASE, 0, MEM_RELEASE | FREE_DECOMMIT, four_regions), Err(ERROR_INVALID_PARAMETER));
}

#[test]
fn validate_win_free_rejects_mapped_and_image_views() {
    const BASE: usize = 0x7d_0000_0000;
    const VIEW_MAPPED: u32 = 0x4_0000;
    const VIEW_IMAGE: u32 = 0x100_0000;
    for mem_type in [VIEW_MAPPED, VIEW_IMAGE] {
        let query = |at: usize| {
            let offset = at.checked_sub(BASE)?;
            (offset < 2 * MIB).then_some(RegionInfo {
                base_address: BASE,
                allocation_base: BASE,
                region_size: 2 * MIB,
                state: MEM_COMMIT,
                mem_type,
            })
        };
        assert_eq!(validate_win_free(BASE, 0, MEM_RELEASE, query), Err(ERROR_INVALID_PARAMETER));
        assert_eq!(validate_win_free(BASE + HOST_PAGE, 0, MEM_RELEASE, query), Err(ERROR_INVALID_PARAMETER));
        assert_eq!(validate_win_free(BASE, 0, FREE_DECOMMIT, query), Err(ERROR_INVALID_PARAMETER));
        assert_eq!(validate_win_free(BASE + HOST_PAGE, 0, FREE_DECOMMIT, query), Err(ERROR_INVALID_PARAMETER));
        assert_eq!(validate_win_free(BASE, HOST_PAGE, FREE_DECOMMIT, query), Err(ERROR_INVALID_PARAMETER));
        assert_eq!(
            validate_win_free(BASE + HOST_PAGE, HOST_PAGE, FREE_DECOMMIT, query),
            Err(ERROR_INVALID_PARAMETER)
        );
    }

    let adjacent = |at: usize| {
        if (BASE..BASE + MIB).contains(&at) {
            Some(RegionInfo {
                base_address: BASE,
                allocation_base: BASE,
                region_size: MIB,
                state: MEM_COMMIT,
                mem_type: MEM_PRIVATE,
            })
        } else if (BASE + MIB..BASE + 2 * MIB).contains(&at) {
            Some(RegionInfo {
                base_address: BASE + MIB,
                allocation_base: BASE + MIB,
                region_size: MIB,
                state: MEM_COMMIT,
                mem_type: VIEW_MAPPED,
            })
        } else {
            None
        }
    };
    assert_eq!(validate_win_free(BASE, 0, MEM_RELEASE, adjacent), Ok((BASE, BASE + MIB, WinPendingKind::Release)));
    assert_eq!(
        validate_win_free(BASE + MIB - HOST_PAGE, 2 * HOST_PAGE, FREE_DECOMMIT, adjacent),
        Err(ERROR_INVALID_ADDRESS)
    );
}

#[cfg(windows)]
mod win_free_tests {
    use super::*;
    use std::sync::Barrier;

    fn fail_commit_oom(_base: usize, _size: usize) -> *mut c_void {
        crate::os::sys::set_last_error(ERROR_COMMITMENT_LIMIT);
        std::ptr::null_mut()
    }

    fn fail_free_access_denied(_addr: *mut c_void, _size: usize, _kind: u32) -> bool {
        crate::os::sys::set_last_error(5);
        false
    }

    #[test]
    fn win_partial_recommit_reclaims_only_rest() {
        let _guard = HELD_RUN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let size = 4 * HOST_PAGE;
        let base = unsafe { crate::os::mem::virtual_alloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        let _run = vesuvite_gpu::titlepages::register(base, base + size, vesuvite_gpu::titlepages::Held::HostImport, Box::new(()))
            .ok().expect("register held run");
        let pin = vesuvite_gpu::pin_reclaim_epoch_for_test();

        assert!(guest_free(base, size, FREE_DECOMMIT));
        let page2 = base + HOST_PAGE;
        let got = XMemVirtualAlloc(page2 as *mut c_void, HOST_PAGE, MEM_COMMIT, 0, PAGE_READWRITE) as usize;
        assert_eq!(got, page2);

        pin.release();
        assert_eq!(query_region(base).map(|r| r.state), Some(MEM_RESERVE));
        assert_eq!(query_region(base + HOST_PAGE).map(|r| r.state), Some(MEM_COMMIT));
        assert_eq!(query_region(base + 2 * HOST_PAGE).map(|r| r.state), Some(MEM_RESERVE));
        assert_eq!(query_region(base + 3 * HOST_PAGE).map(|r| r.state), Some(MEM_RESERVE));

        assert!(guest_free(base, 0, MEM_RELEASE));
    }

    #[test]
    fn win_check_vs_syscall_race() {
        let _guard = HELD_RUN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let size = 4 * HOST_PAGE;
        let base = unsafe { crate::os::mem::virtual_alloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        let _run = vesuvite_gpu::titlepages::register(base, base + size, vesuvite_gpu::titlepages::Held::HostImport, Box::new(()))
            .ok().expect("register held run");
        let pin = vesuvite_gpu::pin_reclaim_epoch_for_test();
        assert!(guest_free(base, size, FREE_DECOMMIT));

        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let commit_ready = Arc::new(Barrier::new(2));

        let unhold_entered = entered.clone();
        let unhold_release = release.clone();
        let unhold_thread = std::thread::spawn(move || {
            let _gate = install_deferred_locked_gate(unhold_entered, unhold_release);
            pin.release();
        });

        entered.wait();
        assert!(WIN_FREE.0.try_lock().is_err(), "deferred closure must hold WIN_FREE across native free");

        let commit_barrier = commit_ready.clone();
        let commit_thread = std::thread::spawn(move || {
            let _gate = install_commit_before_lock_gate(commit_barrier);
            XMemVirtualAlloc(base as *mut c_void, size, MEM_COMMIT, 0, PAGE_READWRITE) as usize
        });

        commit_ready.wait();
        release.wait();

        unhold_thread.join().expect("unhold thread");
        let committed = commit_thread.join().expect("commit thread");
        assert_eq!(committed, base);
        for i in 0..4 {
            assert_eq!(query_region(base + i * HOST_PAGE).map(|r| r.state), Some(MEM_COMMIT));
        }

        assert!(guest_free(base, 0, MEM_RELEASE));
    }

    #[test]
    fn win_release_nonzero_size_rejected() {
        let size = 4 * HOST_PAGE;
        let base = unsafe { crate::os::mem::virtual_alloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        crate::os::sys::set_last_error(0);
        let (ok, retires) = record_retires(|| guest_free(base, HOST_PAGE, MEM_RELEASE));
        assert!(!ok);
        assert!(retires.is_empty());
        assert_eq!(crate::os::sys::get_last_error(), ERROR_INVALID_PARAMETER);
        assert!(guest_free(base, 0, MEM_RELEASE));
    }

    #[test]
    fn win_decommit_size0_non_base_rejected() {
        let size = 4 * HOST_PAGE;
        let base = unsafe { crate::os::mem::virtual_alloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        crate::os::sys::set_last_error(0);
        let (ok, retires) = record_retires(|| guest_free(base + HOST_PAGE, 0, FREE_DECOMMIT));
        assert!(!ok);
        assert!(retires.is_empty());
        assert_eq!(crate::os::sys::get_last_error(), ERROR_INVALID_ADDRESS);
        assert!(guest_free(base, 0, MEM_RELEASE));
    }

    #[test]
    fn win_immediate_failure_preserves_last_error() {
        crate::os::sys::set_last_error(0);
        assert!(!guest_free(0, 0, MEM_RELEASE));
        assert_eq!(crate::os::sys::get_last_error(), ERROR_INVALID_PARAMETER);

        let size = 4 * HOST_PAGE;
        let base = unsafe { crate::os::mem::virtual_alloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        let before = win_free_after_retire_failed();
        {
            let _shim = install_win_free_shim(fail_free_access_denied);
            assert!(!guest_free(base, size, FREE_DECOMMIT));
            assert_eq!(crate::os::sys::get_last_error(), 5);
        }
        assert_eq!(win_free_after_retire_failed(), before + 1);
        assert!(guest_free(base, 0, MEM_RELEASE));
    }

    #[test]
    fn win_commit_into_pending_release_refused() {
        let _guard = HELD_RUN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let size = 4 * HOST_PAGE;
        let base = unsafe { crate::os::mem::virtual_alloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        let _run = vesuvite_gpu::titlepages::register(base, base + size, vesuvite_gpu::titlepages::Held::HostImport, Box::new(()))
            .ok().expect("register held run");
        let pin = vesuvite_gpu::pin_reclaim_epoch_for_test();

        assert!(guest_free(base, 0, MEM_RELEASE));
        crate::os::sys::set_last_error(0);
        let ptr = XMemVirtualAlloc(base as *mut c_void, HOST_PAGE, MEM_COMMIT, 0, PAGE_READWRITE);
        assert!(ptr.is_null());
        assert_eq!(crate::os::sys::get_last_error(), ERROR_INVALID_ADDRESS);

        pin.release();
        assert_eq!(query_region(base).map(|r| r.state), Some(MEM_FREE));
    }

    #[test]
    fn win_failed_partial_recommit_preserves_segments() {
        let _guard = HELD_RUN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let size = 4 * HOST_PAGE;
        let base = unsafe { crate::os::mem::virtual_alloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        let _run = vesuvite_gpu::titlepages::register(base, base + size, vesuvite_gpu::titlepages::Held::HostImport, Box::new(()))
            .ok().expect("register held run");
        let pin = vesuvite_gpu::pin_reclaim_epoch_for_test();

        assert!(guest_free(base, size, FREE_DECOMMIT));
        {
            let _shim = install_win_commit_shim(fail_commit_oom);
            let ptr = XMemVirtualAlloc((base + HOST_PAGE) as *mut c_void, HOST_PAGE, MEM_COMMIT, 0, PAGE_READWRITE);
            assert!(ptr.is_null());
            assert_eq!(crate::os::sys::get_last_error(), ERROR_COMMITMENT_LIMIT);
        }
        {
            let book = WIN_FREE.0.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(book.pending.get(&base).map(|p| p.end), Some(base + size));
        }

        pin.release();
        for i in 0..4 {
            assert_eq!(query_region(base + i * HOST_PAGE).map(|r| r.state), Some(MEM_RESERVE));
        }
        assert!(guest_free(base, 0, MEM_RELEASE));
    }

    #[test]
    fn win_deferred_free_skipped_after_recommit() {
        let _guard = HELD_RUN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let size = 4 * HOST_PAGE;
        let base = unsafe { crate::os::mem::virtual_alloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        let _run = vesuvite_gpu::titlepages::register(base, base + size, vesuvite_gpu::titlepages::Held::HostImport, Box::new(()))
            .ok().expect("register held run");
        let pin = vesuvite_gpu::pin_reclaim_epoch_for_test();

        assert!(guest_free(base, size, FREE_DECOMMIT));
        let ptr = XMemVirtualAlloc(base as *mut c_void, size, MEM_COMMIT, 0, PAGE_READWRITE) as usize;
        assert_eq!(ptr, base);
        unsafe { (base as *mut u8).write_volatile(0x77) };

        pin.release();
        for i in 0..4 {
            assert_eq!(query_region(base + i * HOST_PAGE).map(|r| r.state), Some(MEM_COMMIT));
        }
        assert_eq!(unsafe { (base as *const u8).read_volatile() }, 0x77);
        assert!(guest_free(base, 0, MEM_RELEASE));
    }

    #[test]
    fn win_placeholder_not_retired() {
        const GRAN: usize = 64 * 1024;
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 2 * GRAN, MEM_RESERVE | PAGES_64K, 0, PAGE_NOACCESS) as usize;
        assert_ne!(base, 0);

        let (split_ok, retires) = record_retires(|| guest_free(base, GRAN, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));
        assert!(split_ok);
        assert!(retires.is_empty());

        let (join_ok, retires) = record_retires(|| guest_free(base, 2 * GRAN, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS));
        assert!(join_ok);
        assert!(retires.is_empty());

        crate::os::sys::set_last_error(0);
        let (bad_ok, retires) = record_retires(|| guest_free(0, GRAN, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));
        assert!(!bad_ok);
        assert!(retires.is_empty());
        assert_ne!(crate::os::sys::get_last_error(), 0);

        assert!(guest_free(base, 0, MEM_RELEASE));
    }

    #[test]
    fn win_release_module_resolves_virtual_alloc_imports() {
        use vesuvite_loader::{ImportResolver, Provenance, Resolution};
        use vesuvite_pe::ImportSymbol;

        let resolver = crate::HleResolver::default();
        let expected = [
            ("kernel32.dll", "VirtualFree", title_virtual_free as *const () as usize),
            ("kernel32.dll", "VirtualAlloc", title_virtual_alloc as *const () as usize),
            ("kernel32.dll", "VirtualAllocEx", title_virtual_alloc_ex as *const () as usize),
            ("kernelbase.dll", "VirtualAlloc2", title_virtual_alloc2 as *const () as usize),
            (
                "api-ms-win-core-memory-l1-1-3.dll",
                "VirtualAllocFromApp",
                title_virtual_alloc_from_app as *const () as usize,
            ),
        ];
        for (dll, name, want) in expected {
            match resolver.resolve(dll, &ImportSymbol::Name { hint: 0, name: name.into() }) {
                Resolution::Found { address, provenance } => {
                    assert_eq!(provenance, Provenance::Hle, "{dll}!{name}");
                    assert_eq!(address, want, "{dll}!{name}");
                }
                Resolution::Missing => panic!("expected HLE resolution for {dll}!{name}"),
            }
        }
    }

    #[test]
    fn win_direct_virtual_alloc_import_carves_pending_decommit() {
        use vesuvite_loader::{ImportResolver, Provenance, Resolution};
        use vesuvite_pe::ImportSymbol;

        let resolver = crate::HleResolver::default();
        let resolve_hle = |dll: &str, name: &str| -> usize {
            match resolver.resolve(dll, &ImportSymbol::Name { hint: 0, name: name.into() }) {
                Resolution::Found { address, provenance: Provenance::Hle } => address,
                other => panic!("expected HLE resolution for {dll}!{name}, got {other:?}"),
            }
        };
        let va: extern "win64" fn(*const c_void, usize, u32, u32) -> *mut c_void =
            unsafe { std::mem::transmute(resolve_hle("kernel32.dll", "VirtualAlloc")) };
        let va_ex: extern "win64" fn(HANDLE, *const c_void, usize, u32, u32) -> *mut c_void =
            unsafe { std::mem::transmute(resolve_hle("kernel32.dll", "VirtualAllocEx")) };
        let va2: extern "win64" fn(
            HANDLE,
            *const c_void,
            usize,
            u32,
            u32,
            *mut MEM_EXTENDED_PARAMETER,
            u32,
        ) -> *mut c_void = unsafe { std::mem::transmute(resolve_hle("kernelbase.dll", "VirtualAlloc2")) };
        let va_app: extern "win64" fn(*const c_void, usize, u32, u32) -> *mut c_void = unsafe {
            std::mem::transmute(resolve_hle("api-ms-win-core-memory-l1-1-3.dll", "VirtualAllocFromApp"))
        };

        let _guard = HELD_RUN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let size = 6 * HOST_PAGE;
        let base = unsafe { crate::os::mem::virtual_alloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        let _run = vesuvite_gpu::titlepages::register(base, base + size, vesuvite_gpu::titlepages::Held::HostImport, Box::new(()))
            .ok().expect("register held run");
        let pin = vesuvite_gpu::pin_reclaim_epoch_for_test();

        assert!(guest_free(base, size, FREE_DECOMMIT));

        let p1 = base + HOST_PAGE;
        assert_eq!(va(p1 as *const c_void, HOST_PAGE, MEM_COMMIT, PAGE_READWRITE) as usize, p1);
        unsafe { (p1 as *mut u8).write_volatile(0xA1) };

        let p2 = base + 2 * HOST_PAGE;
        assert_eq!(
            va_ex(unsafe { GetCurrentProcess() }, p2 as *const c_void, HOST_PAGE, MEM_COMMIT, PAGE_READWRITE) as usize,
            p2
        );
        unsafe { (p2 as *mut u8).write_volatile(0xA2) };

        let p3 = base + 3 * HOST_PAGE;
        assert_eq!(
            va2(
                std::ptr::null_mut(),
                p3 as *const c_void,
                HOST_PAGE,
                MEM_COMMIT,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0
            ) as usize,
            p3
        );
        unsafe { (p3 as *mut u8).write_volatile(0xA3) };

        let p4 = base + 4 * HOST_PAGE;
        assert_eq!(va_app(p4 as *const c_void, HOST_PAGE, MEM_COMMIT, PAGE_READWRITE) as usize, p4);
        unsafe { (p4 as *mut u8).write_volatile(0xA4) };

        pin.release();
        assert_eq!(query_region(base).map(|r| r.state), Some(MEM_RESERVE));
        for (idx, byte) in [(1, 0xA1u8), (2, 0xA2), (3, 0xA3), (4, 0xA4)] {
            let page = base + idx * HOST_PAGE;
            assert_eq!(query_region(page).map(|r| r.state), Some(MEM_COMMIT));
            assert_eq!(unsafe { (page as *const u8).read_volatile() }, byte);
        }
        assert_eq!(query_region(base + 5 * HOST_PAGE).map(|r| r.state), Some(MEM_RESERVE));

        assert!(guest_free(base, 0, MEM_RELEASE));
    }

    #[test]
    fn win_mapped_view_release_rejected_no_retire() {
        use windows_sys::Win32::System::Memory::{FILE_MAP_READ, MEM_MAPPED, MapViewOfFile, UnmapViewOfFile};

        let mapping = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                HOST_PAGE as u32,
                std::ptr::null(),
            )
        };
        assert!(!mapping.is_null());
        let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, HOST_PAGE) };
        let view_addr = view.Value as usize;
        assert_ne!(view_addr, 0);
        assert_eq!(query_region(view_addr).map(|r| r.mem_type), Some(MEM_MAPPED));

        for (sz, kind) in [(0, MEM_RELEASE), (0, FREE_DECOMMIT), (HOST_PAGE, FREE_DECOMMIT)] {
            crate::os::sys::set_last_error(0);
            let (ok, retires) = record_retires(|| guest_free(view_addr, sz, kind));
            assert!(!ok, "mapped view must reject size={sz:#x} kind={kind:#x}");
            assert!(retires.is_empty(), "mapped view rejection must not retire");
            assert_eq!(crate::os::sys::get_last_error(), ERROR_INVALID_PARAMETER);
        }

        assert_ne!(unsafe { UnmapViewOfFile(view) }, 0);
        assert_ne!(unsafe { CloseHandle(mapping) }, 0);
    }

    #[test]
    fn win_direct_virtual_alloc_real_process_handle_carves_pending_decommit() {
        use vesuvite_loader::{ImportResolver, Provenance, Resolution};
        use vesuvite_pe::ImportSymbol;
        use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle};
        use windows_sys::Win32::System::Threading::{GetCurrentProcessId, OpenProcess, PROCESS_VM_OPERATION};

        let resolver = crate::HleResolver::default();
        let resolve_hle = |dll: &str, name: &str| -> usize {
            match resolver.resolve(dll, &ImportSymbol::Name { hint: 0, name: name.into() }) {
                Resolution::Found { address, provenance: Provenance::Hle } => address,
                other => panic!("expected HLE resolution for {dll}!{name}, got {other:?}"),
            }
        };
        let va_ex: extern "win64" fn(HANDLE, *const c_void, usize, u32, u32) -> *mut c_void =
            unsafe { std::mem::transmute(resolve_hle("kernel32.dll", "VirtualAllocEx")) };
        let va2: extern "win64" fn(HANDLE, *const c_void, usize, u32, u32, *mut MEM_EXTENDED_PARAMETER, u32) -> *mut c_void =
            unsafe { std::mem::transmute(resolve_hle("kernelbase.dll", "VirtualAlloc2")) };

        let opened = unsafe { OpenProcess(PROCESS_VM_OPERATION, 0, GetCurrentProcessId()) };
        assert!(!opened.is_null());
        let mut dup: HANDLE = std::ptr::null_mut();
        assert_ne!(
            unsafe {
                DuplicateHandle(
                    GetCurrentProcess(),
                    GetCurrentProcess(),
                    GetCurrentProcess(),
                    &mut dup,
                    0,
                    0,
                    DUPLICATE_SAME_ACCESS,
                )
            },
            0
        );
        assert!(!dup.is_null());

        let _guard = HELD_RUN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let size = 4 * HOST_PAGE;
        let base = unsafe { crate::os::mem::virtual_alloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        let _run = vesuvite_gpu::titlepages::register(base, base + size, vesuvite_gpu::titlepages::Held::HostImport, Box::new(()))
            .ok()
            .expect("register held run");
        let pin = vesuvite_gpu::pin_reclaim_epoch_for_test();

        assert!(guest_free(base, size, FREE_DECOMMIT));

        let p1 = base + HOST_PAGE;
        assert_eq!(va_ex(opened, p1 as *const c_void, HOST_PAGE, MEM_COMMIT, PAGE_READWRITE) as usize, p1);
        unsafe { (p1 as *mut u8).write_volatile(0xB1) };

        let p2 = base + 2 * HOST_PAGE;
        assert_eq!(
            va2(dup, p2 as *const c_void, HOST_PAGE, MEM_COMMIT, PAGE_READWRITE, std::ptr::null_mut(), 0) as usize,
            p2
        );
        unsafe { (p2 as *mut u8).write_volatile(0xB2) };

        pin.release();
        assert_eq!(query_region(base).map(|r| r.state), Some(MEM_RESERVE));
        assert_eq!(query_region(p1).map(|r| r.state), Some(MEM_COMMIT));
        assert_eq!(unsafe { (p1 as *const u8).read_volatile() }, 0xB1);
        assert_eq!(query_region(p2).map(|r| r.state), Some(MEM_COMMIT));
        assert_eq!(unsafe { (p2 as *const u8).read_volatile() }, 0xB2);
        assert_eq!(query_region(base + 3 * HOST_PAGE).map(|r| r.state), Some(MEM_RESERVE));

        assert!(guest_free(base, 0, MEM_RELEASE));
        assert_ne!(unsafe { CloseHandle(dup) }, 0);
        assert_ne!(unsafe { CloseHandle(opened) }, 0);
    }
}
