use super::*;

fn empty_guards() -> Guards {
    Guards {
        protected: BTreeSet::new(),
        clean: BTreeSet::new(),
        absent: BTreeSet::new(),
        alias: BTreeMap::new(),
        alias_of: BTreeMap::new(),
        views: BTreeSet::new(),
        guarded_at: BTreeMap::new(),
        hot: BTreeMap::new(),
        #[cfg(target_os = "linux")]
        pending_journal: Vec::new(),
    }
}

#[test]
fn parse_hot_duration_respects_explicit_values_and_zero_opt_out() {
    assert_eq!(parse_hot_duration(Some("0")), None);
    assert_eq!(parse_hot_duration(Some(" 0.0 ")), None);
    assert_eq!(parse_hot_duration(Some("-5")), None);
    assert_eq!(parse_hot_duration(Some("NaN")), None);
    assert_eq!(parse_hot_duration(Some("inf")), None);
    assert_eq!(parse_hot_duration(Some("20")), Some(std::time::Duration::from_millis(20)));
    assert_eq!(
        parse_hot_duration(Some(" 35.5 ")),
        Some(std::time::Duration::from_secs_f64(0.0355))
    );
    assert_eq!(parse_hot_duration(Some("25000")), Some(std::time::Duration::from_secs(10)));
}

#[cfg(target_os = "linux")]
#[test]
fn linux_hot_default_is_20ms_when_unset_or_invalid() {
    assert_eq!(parse_hot_duration(None), Some(std::time::Duration::from_millis(20)));
    assert_eq!(parse_hot_duration(Some("")), Some(std::time::Duration::from_millis(20)));
    assert_eq!(parse_hot_duration(Some("invalid")), Some(std::time::Duration::from_millis(20)));
    assert_eq!(parse_hot_duration(Some("0")), None);
    assert_eq!(parse_hot_duration(Some("50")), Some(std::time::Duration::from_millis(50)));
}

#[cfg(target_os = "linux")]
#[test]
fn parse_maps_line_handles_permissions_and_bounds() {
    assert_eq!(
        parse_maps_line(b"7f87d1acf000-7f87d1adf000 ---p 00000000 00:00 0"),
        Some((0x7f87_d1ac_f000, 0x7f87_d1ad_f000, false, false))
    );
    assert_eq!(
        parse_maps_line(b"7f87d1acf000-7f87d1adf000 r--p 00000000 00:00 0"),
        Some((0x7f87_d1ac_f000, 0x7f87_d1ad_f000, true, false))
    );
    assert_eq!(
        parse_maps_line(b"7f87d1acf000-7f87d1adf000 rw-s 00000000 00:00 0"),
        Some((0x7f87_d1ac_f000, 0x7f87_d1ad_f000, true, true))
    );
    assert_eq!(
        parse_maps_line(b"ffffffffff600000-ffffffffff601000 --xp 00000000 00:00 0 [vsyscall]"),
        Some((0xffff_ffff_ff60_0000, 0xffff_ffff_ff60_1000, false, false))
    );
    assert_eq!(parse_maps_line(b""), None);
    assert_eq!(parse_maps_line(b"not-a-hex-range rw-p"), None);
}

#[cfg(target_os = "linux")]
#[test]
fn linux_region_and_accessibility_classify_mmap_protections() {
    struct MmapRegion {
        ptr: *mut std::ffi::c_void,
        len: usize,
    }
    impl Drop for MmapRegion {
        fn drop(&mut self) {
            unsafe {
                libc::munmap(self.ptr, self.len);
            }
        }
    }
    let len = 3 * BLOCK;
    let hint = 0x2400_0000_0000usize as *mut std::ffi::c_void;
    let mut ptr = unsafe {
        libc::mmap(
            hint,
            len,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
            -1,
            0,
        )
    };
    if ptr == libc::MAP_FAILED {
        ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
    }
    assert_ne!(ptr, libc::MAP_FAILED);
    let _region = MmapRegion { ptr, len };
    let aligned = ((ptr as usize) + BLOCK - 1) & !(BLOCK - 1);
    let block = aligned / BLOCK;

    assert!(!accessible(aligned, false));
    assert!(!accessible(aligned, true));
    assert!(!writable(aligned));
    assert!(uncommitted_end(block) >= block + 2);
    assert!(matches!(
        linux_region_stream(aligned),
        Some(LinuxRegion::Mapped { read: false, write: false, .. })
    ));

    assert_eq!(unsafe { libc::mprotect(aligned as *mut std::ffi::c_void, BLOCK, libc::PROT_READ) }, 0);
    assert!(accessible(aligned, false));
    assert!(accessible(aligned + 123, false));
    assert!(!accessible(aligned, true));
    assert!(!writable(aligned));
    assert_eq!(uncommitted_end(block), block);
    assert!(uncommitted_end(block + 1) >= block + 2);
    assert!(matches!(
        linux_region_stream(aligned),
        Some(LinuxRegion::Mapped { read: true, write: false, .. })
    ));

    assert_eq!(
        unsafe { libc::mprotect(aligned as *mut std::ffi::c_void, BLOCK, libc::PROT_READ | libc::PROT_WRITE) },
        0
    );
    assert!(accessible(aligned, false));
    assert!(accessible(aligned, true));
    assert!(writable(aligned));
    assert!(writable(aligned + 4095));
    assert_eq!(uncommitted_end(block), block);
    assert!(matches!(
        linux_region_stream(aligned),
        Some(LinuxRegion::Mapped { read: true, write: true, .. })
    ));

    assert_eq!(unsafe { libc::munmap(aligned as *mut std::ffi::c_void, BLOCK) }, 0);
    assert!(!accessible(aligned, false));
    assert!(!accessible(aligned, true));
    assert!(!writable(aligned));
    assert_eq!(uncommitted_end(block), block + 1);
    assert!(matches!(
        linux_region_stream(aligned),
        Some(LinuxRegion::Unmapped { next_start: Some(next) }) if next == aligned + BLOCK
    ));

    unsafe {
        *libc::__errno_location() = libc::EAGAIN;
    }
    assert!(!accessible(aligned, false));
    assert!(!writable(aligned));
    assert_eq!(uncommitted_end(block), block + 1);
    assert_eq!(unsafe { *libc::__errno_location() }, libc::EAGAIN);
}

#[cfg(target_os = "linux")]
#[test]
fn linux_writes_guards_range_and_drains_pending_journal() {
    let _serial = super::pagemap_tests::WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    struct MmapRegion {
        ptr: *mut std::ffi::c_void,
        len: usize,
    }
    impl Drop for MmapRegion {
        fn drop(&mut self) {
            unsafe {
                libc::munmap(self.ptr, self.len);
            }
        }
    }
    struct WatchCleanup(usize);
    impl Drop for WatchCleanup {
        fn drop(&mut self) {
            title_memory_remapped(self.0, BLOCK);
        }
    }
    let len = 2 * BLOCK;
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    assert_ne!(ptr, libc::MAP_FAILED);
    let _region = MmapRegion { ptr, len };
    let aligned = ((ptr as usize) + BLOCK - 1) & !(BLOCK - 1);
    let block = aligned / BLOCK;
    let _cleanup = WatchCleanup(aligned);
    unsafe {
        *(aligned as *mut u8) = 0x42;
    }

    let (ask1, w1) = writes(aligned, aligned + BLOCK).expect("linux writes should succeed");
    assert!(ask1 >= 1);
    assert_eq!(w1.len(), 1);
    assert_eq!(w1[0].0, block);
    assert!(w1[0].1 >= 1 && w1[0].1 <= ask1);
    assert!(accessible(aligned, false));
    if pagemap::is_active() {
        assert!(writable(aligned));
    } else {
        assert!(!writable(aligned));
    }

    let (ask2, w2) = writes(aligned, aligned + BLOCK).expect("linux writes should succeed");
    assert!(ask2 >= ask1);
    assert_eq!(w2, w1);
}

#[test]
fn normalize_ahead_and_ahead_covers_match_page_union() {
    // Empty
    let mut ahead = Vec::new();
    normalize_ahead(&mut ahead);
    assert!(ahead.is_empty());
    assert!(!ahead_covers(&ahead, 0, 1));
    assert!(!ahead_covers(&ahead, 0, 0));

    // Unsorted, overlapping, nested, and adjacent runs normalize to disjoint sorted spans.
    let mut ahead = vec![(20, 30), (5, 10), (10, 15), (7, 12), (25, 40), (50, 55)];
    normalize_ahead(&mut ahead);
    assert_eq!(ahead, vec![(5, 15), (20, 40), (50, 55)]);

    assert!(ahead_covers(&ahead, 5, 15));
    assert!(ahead_covers(&ahead, 8, 12));
    assert!(ahead_covers(&ahead, 20, 40));
    assert!(ahead_covers(&ahead, 50, 55));
    assert!(!ahead_covers(&ahead, 4, 10));
    assert!(!ahead_covers(&ahead, 14, 16));
    assert!(!ahead_covers(&ahead, 15, 20));
    assert!(!ahead_covers(&ahead, 54, 56));
    // Explicit boundary cases: empty, reversed, spanning two adjacent runs,
    // touching an endpoint without containment, and arithmetic near usize::MAX.
    assert!(ahead_covers(&ahead, 5, 5));
    assert!(ahead_covers(&ahead, 15, 15));
    assert!(!ahead_covers(&ahead, 16, 16));
    assert!(!ahead_covers(&ahead, 0, 0));
    assert!(!ahead_covers(&ahead, 12, 8));
    assert!(!ahead_covers(&ahead, 20, 19));
    // Touching endpoints without being contained:
    assert!(!ahead_covers(&ahead, 4, 5));
    assert!(!ahead_covers(&ahead, 15, 16));
    assert!(!ahead_covers(&ahead, 4, 6));
    assert!(!ahead_covers(&ahead, 14, 16));
    assert!(!ahead_covers(&ahead, 19, 21));
    assert!(!ahead_covers(&ahead, 39, 41));
    // Spanning two adjacent runs merged by normalize_ahead ((5, 10) + (10, 15) -> (5, 15)):
    assert!(ahead_covers(&ahead, 8, 12));
    assert!(ahead_covers(&ahead, 5, 15));
    // Spanning across a 1-page gap between disjoint runs ((15, 20) gap):
    assert!(!ahead_covers(&ahead, 14, 21));

    // Arithmetic near usize::MAX:
    let max = usize::MAX;
    let mut hi = vec![(max - 20, max - 10), (max - 10, max), (max - 15, max - 5)];
    normalize_ahead(&mut hi);
    assert_eq!(hi, vec![(max - 20, max)]);
    assert!(ahead_covers(&hi, max - 20, max));
    assert!(ahead_covers(&hi, max - 1, max));
    assert!(ahead_covers(&hi, max, max));
    assert!(!ahead_covers(&hi, max - 21, max));
    assert!(!ahead_covers(&hi, max, max - 1));
    let mut hi_set: BTreeSet<usize> = (max - 4..max).collect();
    assert_eq!(first_missing(&hi_set, max - 4, max), max);
    assert_eq!(missing_runs(&hi_set, max - 4, max), Vec::new());
    hi_set.remove(&(max - 2));
    assert_eq!(first_missing(&hi_set, max - 4, max), max - 2);
    assert_eq!(missing_runs(&hi_set, max - 4, max), vec![(max - 2, max - 1)]);
    assert_eq!(first_missing(&hi_set, max, max), max);
    assert_eq!(missing_runs(&hi_set, max, max), Vec::new());

    // Randomized equivalence: normalize_ahead, incremental insert_ahead_run,
    // and ahead_covers vs exact page-union coverage.
    let mut seed = 0x5EED_CAFE_1234_5678u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..500 {
        let mut covered = [false; 128];
        let mut raw = Vec::new();
        let mut incremental = Vec::new();
        let count = (next() % 16) as usize;
        for _ in 0..count {
            let a = (next() % 120) as usize;
            let len = 1 + (next() % 16) as usize;
            let b = (a + len).min(128);
            raw.push((a, b));
            insert_ahead_run(&mut incremental, a, b);
            for slot in &mut covered[a..b] {
                *slot = true;
            }
        }
        let mut norm = raw;
        normalize_ahead(&mut norm);
        assert_eq!(incremental, norm);
        for w in norm.windows(2) {
            assert!(w[0].0 < w[0].1);
            assert!(w[0].1 < w[1].0);
        }
        for _ in 0..64 {
            let a = (next() % 128) as usize;
            let b = (a + 1 + (next() % 20) as usize).min(128);
            let expected = covered[a..b].iter().all(|&c| c);
            assert_eq!(ahead_covers(&norm, a, b), expected, "norm={norm:?} query=({a},{b})");
        }
    }
}

#[test]
fn ask_once_uncovered_normalizes_incrementally_and_counts_kernel_asks() {
    let p = |page: usize| page * PAGE;

    // 1. Adjacent asks merge immediately so a later query spanning their union issues 0 extra asks.
    let mut ahead = Vec::new();
    let mut asks = 0usize;
    let added = ask_once_uncovered(
        &mut ahead,
        &[(p(10), p(20)), (p(20), p(30)), (p(15), p(25))],
        |_| false,
        |_, _| {
            asks += 1;
            true
        },
    );
    assert_eq!(ahead, vec![(10, 30)]);
    assert_eq!(asks, 2);
    assert_eq!(added, vec![(10, 20), (20, 30)]);

    // 2. Partially overlapping asks merge immediately so a third range covered by their union issues 0 asks.
    let mut ahead = Vec::new();
    let mut asks = 0usize;
    let added = ask_once_uncovered(
        &mut ahead,
        &[(p(10), p(22)), (p(18), p(30)), (p(12), p(28))],
        |_| false,
        |_, _| {
            asks += 1;
            true
        },
    );
    assert_eq!(ahead, vec![(10, 30)]);
    assert_eq!(asks, 2);
    assert_eq!(added, vec![(10, 22), (18, 30)]);

    // 3. Nested, disjoint, empty, reversed, out-of-order, pre-existing ahead, and known-view ranges.
    let mut ahead = vec![(100, 110)];
    let mut asks = 0usize;
    let mut views = 0usize;
    let added = ask_once_uncovered(
        &mut ahead,
        &[
            (p(50), p(50)),       // empty -> ignored
            (p(60), p(55)),       // reversed -> ignored
            (p(102), p(108)),     // nested inside pre-existing ahead -> 0 asks
            (p(40), p(50)),       // out-of-order disjoint -> ask #1
            (p(42), p(48)),       // nested inside newly added (40, 50) -> 0 asks
            (p(10), p(20)),       // out-of-order before (40, 50) -> ask #2
            (p(70), p(75)),       // known view -> skipped without ask
            (p(110), p(120)),     // adjacent to pre-existing (100, 110) -> ask #3, merges to (100, 120)
            (p(105), p(115)),     // spans pre-existing + newly added -> covered, 0 asks
            (p(200), p(210)),     // failed kernel ask -> not added
        ],
        |first| {
            if first == 70 {
                views += 1;
                true
            } else {
                false
            }
        },
        |first, _last| {
            asks += 1;
            first != 200
        },
    );
    assert_eq!(ahead, vec![(10, 20), (40, 50), (100, 120)]);
    assert_eq!(views, 1);
    assert_eq!(asks, 4); // (40,50), (10,20), (110,120), failed (200,210)
    assert_eq!(added, vec![(40, 50), (10, 20), (110, 120)]);

    // 4. Address arithmetic near usize::MAX (div_ceil(PAGE) must not overflow).
    let mut ahead = Vec::new();
    let mut asks = 0usize;
    let top_start = usize::MAX - 2 * PAGE + 1;
    let added = ask_once_uncovered(
        &mut ahead,
        &[(top_start, usize::MAX)],
        |_| false,
        |_, _| {
            asks += 1;
            true
        },
    );
    assert_eq!(asks, 1);
    let expected_pair = (top_start / PAGE, usize::MAX.div_ceil(PAGE));
    assert_eq!(ahead, vec![expected_pair]);
    assert_eq!(added, vec![expected_pair]);
    assert!(ahead_covers(&ahead, expected_pair.0, expected_pair.1));
}

#[test]
fn first_missing_and_missing_runs_match_reference() {
    let full: BTreeSet<usize> = (100..200).collect();
    assert_eq!(first_missing(&full, 100, 200), 200);
    let runs = missing_runs(&full, 100, 200);
    assert!(runs.is_empty());
    // All-clean fast path must perform zero heap allocation.
    assert_eq!(runs.capacity(), 0);

    // Empty or inverted ranges.
    assert_eq!(first_missing(&full, 150, 150), 150);
    assert_eq!(first_missing(&full, 160, 150), 150);
    assert_eq!(missing_runs(&full, 150, 150).capacity(), 0);
    assert_eq!(missing_runs(&full, 160, 150).capacity(), 0);

    // Randomized equivalence against element-by-element scan.
    let mut seed = 0xDEAD_BEEF_9876_5432u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..500 {
        let mut set = BTreeSet::new();
        let density = (next() % 101) as usize;
        for b in 0..128usize {
            if ((next() % 100) as usize) < density {
                set.insert(b);
            }
        }
        let first = (next() % 128) as usize;
        let last = first + (next() % (129 - first) as u64) as usize;
        let expected_first = (first..last).find(|b| !set.contains(b)).unwrap_or(last);
        assert_eq!(first_missing(&set, first, last), expected_first);

        let runs = missing_runs(&set, first, last);
        let mut expanded = Vec::new();
        for &(a, b) in &runs {
            assert!(a < b);
            expanded.extend(a..b);
        }
        for w in runs.windows(2) {
            assert!(w[0].1 < w[1].0, "runs must be non-adjacent: {runs:?}");
        }
        let expected_missing: Vec<usize> = (first..last).filter(|b| !set.contains(b)).collect();
        assert_eq!(expanded, expected_missing);
        if expected_missing.is_empty() {
            assert_eq!(runs.capacity(), 0);
        }
    }
}

#[test]
fn open_into_single_block_and_multi_block_match() {
    let mut g = empty_guards();
    // Empty guards -> fast false, no pushes.
    let mut to_open = Vec::new();
    assert!(!open_into(&mut g, 4 * BLOCK, 5 * BLOCK, &mut to_open));
    assert!(to_open.is_empty());

    // Single-block hit (no aliases).
    g.protected.extend([4, 5, 6]);
    g.clean.extend([4, 5, 6]);
    assert!(open_into(&mut g, 5 * BLOCK + 128, 5 * BLOCK + 129, &mut to_open));
    assert_eq!(to_open, vec![5]);
    assert!(!g.protected.contains(&5));
    assert!(!g.clean.contains(&5));
    assert!(g.protected.contains(&4) && g.protected.contains(&6));

    // Single-block miss (already opened).
    to_open.clear();
    assert!(!open_into(&mut g, 5 * BLOCK, 5 * BLOCK + 1, &mut to_open));
    assert!(to_open.is_empty());

    // Alias-block write opens the shown guarded block even if alias itself is also protected
    // (protected alias skips VirtualProtect in release_aliases so this is pure state test).
    g.protected.insert(10);
    g.clean.insert(10);
    g.protected.insert(20);
    g.clean.insert(20);
    g.alias.entry(20).or_default().insert(10);
    g.alias_of.entry(10).or_default().insert(20);
    to_open.clear();
    assert!(open_into(&mut g, 20 * BLOCK, 20 * BLOCK + 1, &mut to_open));
    assert!(to_open.contains(&20));
    assert!(to_open.contains(&10));
    assert!(!g.protected.contains(&10));
    assert!(!g.protected.contains(&20));
    assert!(g.alias.is_empty());
    assert!(g.alias_of.is_empty());
}

#[test]
#[ignore = "manual release benchmark"]
fn benchmark_watch_clean_guard_and_ahead_bsearch() {
    use std::hint::black_box;
    use std::time::Instant;

    // 1. Clean & sparse-dirty 174 MiB view heap (2,784 x 64 KiB blocks).
    const BLOCKS: usize = 2_784;
    const ITERS_GUARD: usize = 20_000;
    let clean_all: BTreeSet<usize> = (0..BLOCKS).collect();
    let mut clean_sparse = clean_all.clone();
    clean_sparse.remove(&10);
    clean_sparse.remove(&1_392);
    clean_sparse.remove(&2_780);

    let old_guard_scan = |set: &BTreeSet<usize>| -> usize {
        let clean: Vec<usize> = set.range(0..BLOCKS).copied().collect();
        let mut next_clean = 0;
        let mut dirty = 0usize;
        for block in 0..=BLOCKS {
            while next_clean < clean.len() && clean[next_clean] < block {
                next_clean += 1;
            }
            let is_clean = next_clean < clean.len() && clean[next_clean] == block;
            if block < BLOCKS && !is_clean {
                dirty += 1;
            }
        }
        dirty
    };

    let t0 = Instant::now();
    let mut old_clean_sum = 0usize;
    for _ in 0..ITERS_GUARD {
        old_clean_sum += old_guard_scan(black_box(&clean_all));
    }
    let old_clean_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let mut new_clean_sum = 0usize;
    for _ in 0..ITERS_GUARD {
        let runs = missing_runs(black_box(&clean_all), 0, BLOCKS);
        new_clean_sum += runs.len();
    }
    let new_clean_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(old_clean_sum, 0);
    assert_eq!(new_clean_sum, 0);

    let t2 = Instant::now();
    let mut old_sparse_sum = 0usize;
    for _ in 0..ITERS_GUARD {
        old_sparse_sum += old_guard_scan(black_box(&clean_sparse));
    }
    let old_sparse_ms = t2.elapsed().as_secs_f64() * 1000.0;

    let t3 = Instant::now();
    let mut new_sparse_sum = 0usize;
    for _ in 0..ITERS_GUARD {
        let runs = missing_runs(black_box(&clean_sparse), 0, BLOCKS);
        for (a, b) in runs {
            new_sparse_sum += b - a;
        }
    }
    let new_sparse_ms = t3.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(old_sparse_sum, new_sparse_sum);

    // 2. ahead_covers binary search vs linear scan over 256 runs.
    let mut ahead: Vec<(usize, usize)> = (0..256).map(|i| (i * 100, i * 100 + 80)).collect();
    normalize_ahead(&mut ahead);
    let queries: Vec<(usize, usize)> = (0..1024)
        .map(|i| {
            let run = (i * 37) % 256;
            if i % 5 == 0 {
                (run * 100 + 85, run * 100 + 90) // miss
            } else {
                (run * 100 + 10, run * 100 + 40) // hit
            }
        })
        .collect();
    const ROUNDS: usize = 4_000;

    let t4 = Instant::now();
    let mut old_hits = 0usize;
    for _ in 0..ROUNDS {
        for &(first, last) in &queries {
            if black_box(&ahead).iter().any(|&(a, b)| a <= first && last <= b) {
                old_hits += 1;
            }
        }
    }
    let old_ahead_ms = t4.elapsed().as_secs_f64() * 1000.0;

    let t5 = Instant::now();
    let mut new_hits = 0usize;
    for _ in 0..ROUNDS {
        for &(first, last) in &queries {
            if ahead_covers(black_box(&ahead), first, last) {
                new_hits += 1;
            }
        }
    }
    let new_ahead_ms = t5.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(old_hits, new_hits);

    println!(
        "watch all-clean guard (2784 blks x {ITERS_GUARD}): old={old_clean_ms:.2} ms -> new={new_clean_ms:.2} ms ({:.2}x)",
        old_clean_ms / new_clean_ms
    );
    println!(
        "watch sparse-dirty guard (3/2784 dirty x {ITERS_GUARD}): old={old_sparse_ms:.2} ms -> new={new_sparse_ms:.2} ms ({:.2}x)",
        old_sparse_ms / new_sparse_ms
    );
    println!(
        "watch ahead lookup (256 runs x {} queries): old={old_ahead_ms:.2} ms -> new={new_ahead_ms:.2} ms ({:.2}x)",
        ROUNDS * queries.len(),
        old_ahead_ms / new_ahead_ms
    );
}

#[test]
fn written_keeps_each_pages_latest_asking_and_logs_every_noting_up_to_its_cap() {
    let mut w = Written::new();
    w.note(5, 3);
    w.note(5, 2);
    w.note(9, 4);
    assert_eq!((w.get(&5), w.get(&9)), (Some(&3), Some(&4)), "a later noting never lowers an earlier asking");
    assert_eq!((w.log.as_slice(), w.end()), (&[5, 5, 9][..], 3));
    for i in 0..LOG_MAX {
        w.note(i % 16, 7);
    }
    assert_eq!(w.end(), 3 + LOG_MAX as u64, "the mark counts every noting");
    assert_eq!(w.log_base, LOG_MAX as u64, "past the cap the notings are dropped whole");
    assert_eq!(w.log.len(), 3);
}

#[test]
fn prep_cost_line_reads_and_resets_every_counter() {
    use std::sync::atomic::Ordering::Relaxed;
    let prep: [AtomicU64; PREP_LEN] = std::array::from_fn(|i| AtomicU64::new(i as u64 + 1));
    let locks: [AtomicU64; LOCK_LEN] = std::array::from_fn(|i| AtomicU64::new(100 + i as u64));
    assert_eq!(
        swap_prep_counts(&prep, &locks),
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 100, 101, 102, 103],
        "every counter is read, in the line's order"
    );
    assert_eq!(swap_prep_counts(&prep, &locks), [0; COST_LEN], "and reset");

    for slot in prep.iter().chain(locks.iter()) {
        slot.store(5, Relaxed);
    }
    assert_eq!(drain_prep_line(&prep, &locks, 0.0), None, "a line without frames says nothing");
    assert_eq!(swap_prep_counts(&prep, &locks), [0; COST_LEN], "and still resets");
    assert_eq!(drain_prep_line(&prep, &locks, 1.0), None, "nothing counted, nothing said");
    prep[Prep::Asks as usize].store(3, Relaxed);
    let line = drain_prep_line(&prep, &locks, 1.0).expect("a counted ask is said");
    assert!(line.contains("asks=3.0"), "{line}");
    assert_eq!(swap_prep_counts(&prep, &locks), [0; COST_LEN], "a line resets what it says");

    let mut c = [0u64; COST_LEN];
    c[Prep::Asks as usize] = 10;
    c[Prep::Runs as usize] = 4;
    c[Prep::Scans as usize] = 5;
    c[Prep::Ioctls as usize] = 6;
    c[Prep::IoctlUs as usize] = 900;
    c[Prep::WalkedBytes as usize] = 8 * PAGE as u64;
    c[Prep::AskedBlocks as usize] = 40;
    c[Prep::Dirty as usize] = 12;
    c[Prep::Notes as usize] = 20;
    c[Prep::Registers as usize] = 3;
    c[PREP_LEN] = 500;
    c[PREP_LEN + 1] = 250;
    c[PREP_LEN + 2] = 1;
    c[PREP_LEN + 3] = 3;
    assert_eq!(
        format_prep_cost(&c, 2.0),
        "watch_cost: per frame asks=5.0 runs=2.0 scans=2.5 ioctls=3.0 ioctl_us=450 walked_blocks=4.0 asked_blocks=20.0 \
         dirty_blocks=6.0 notes=10.0 registers=1.50 guards_wait_us=250 journal_wait_us=125 long_waits=2.00"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn ahead_gap_parses_kib_and_defaults_to_8_mib() {
    let default = (8 << 20) / PAGE;
    assert_eq!(parse_ahead_gap(None), default);
    assert_eq!(parse_ahead_gap(Some("8192")), default);
    assert_eq!(parse_ahead_gap(Some(" 1024 ")), 16);
    assert_eq!(parse_ahead_gap(Some("64")), 1);
    assert_eq!(parse_ahead_gap(Some("63")), 0, "under a page is no page");
    assert_eq!(parse_ahead_gap(Some("0")), 0, "0 joins only pages that touch");
    for unusable in ["", "abc", "-1", "1.5", "8 MiB"] {
        assert_eq!(parse_ahead_gap(Some(unusable)), default, "{unusable:?} is the default");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn ahead_gap_parse_saturates_instead_of_overflowing() {
    assert_eq!(parse_ahead_gap(Some(&usize::MAX.to_string())), usize::MAX);
    assert_eq!(parse_ahead_gap(Some(&(1usize << 54).to_string())), usize::MAX, "the byte count overflows at 2^54 KiB");
    assert_eq!(parse_ahead_gap(Some(&((1usize << 54) - 1).to_string())), ((1usize << 54) - 1) * 1024 / PAGE);
    assert_eq!(parse_ahead_gap(Some("99999999999999999999999")), (8 << 20) / PAGE, "beyond the integer is unusable, not a wrap");
}

#[test]
fn ahead_gap_join_never_overflows_at_usize_max() {
    let pieces = [(10, 11), (12, 13), (usize::MAX - 8, usize::MAX - 4)];
    assert_eq!(run_end(&pieces, 0, usize::MAX), 2, "the far piece is past AHEAD_MAX, not wrapped back in");
    assert_eq!(run_end(&pieces, 2, usize::MAX), 3);
    assert_eq!(run_end(&[(0, 1), (1, 2), (3, 4)], 0, 0), 2, "gap 0 joins touching pieces only");
    assert_eq!(run_end(&[(0, 1), (2, 3)], 0, 1), 2, "a gap of one page joins across one page");
    assert_eq!(run_end(&[(0, 1), (3, 4)], 0, 1), 1);
}
