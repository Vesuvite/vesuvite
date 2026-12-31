use super::*;

#[test]
fn heap_range_check_rejects_overflow_and_out_of_bounds() {
    assert!(heap_range_fits(16, 8, 8));
    assert!(heap_range_fits(16, 16, 0));
    assert!(!heap_range_fits(16, 8, 9));
    assert!(!heap_range_fits(16, usize::MAX - 7, 16));
}

#[test]
fn audio_lock_is_off_until_asked() {
    assert!(!env_switch_on_value(None));
    assert!(!env_switch_on_value(Some("")));
    assert!(!env_switch_on_value(Some("0")));
    assert!(!env_switch_on_value(Some(" off ")));
    assert!(!env_switch_on_value(Some("False")));
    assert!(env_switch_on_value(Some("1")));
    assert!(env_switch_on_value(Some("on")));
    assert!(env_switch_on_value(Some("TRUE")));
}

#[test]
fn the_coprocessor_table_has_room_after_its_last_method() {
    let bytes = size_of::<AcpMethods>();
    assert!(bytes >= (6 + 8) * 8, "{bytes} bytes of table");
    let table = std::ptr::from_ref(&ACP_METHODS).cast::<*const ()>();
    let mut seen = Vec::new();
    for index in 6..6 + 8 {
        // SAFETY: a `repr(C)` table of function pointers, of at least this many.
        let entry = unsafe { table.add(index).read() };
        assert!(!entry.is_null(), "entry {index}");
        assert!(!seen.contains(&entry), "entry {index} repeats");
        seen.push(entry);
        type Spare = extern "win64" fn(*mut Acp) -> HRESULT;
        // SAFETY: a spare entry, which takes the object and returns a result.
        let spare: Spare = unsafe { std::mem::transmute(entry) };
        assert_eq!(
            spare(std::ptr::null_mut()),
            crate::modules::xasync::E_NOTIMPL
        );
    }
}

#[test]
fn heap_maps_every_byte_of_a_block() {
    let _serial = lock(&CONTEXT_TESTS);
    let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x100, 128, 1), S_OK);
    assert!(apu != 0 && apu.is_multiple_of(128));
    let inner = ptr.cast::<u8>().wrapping_add(0x40).cast_const().cast();
    assert_eq!(ApuMapVirtualAddress(inner), apu + 0x40);
    assert!(ApuIsVirtualAddressValid(ptr, 128));
    assert_eq!(heap_unmap(apu + 4), Some(ptr.cast::<u8>().wrapping_add(4)));
    ApuFree(ptr);
    assert_eq!(ApuMapVirtualAddress(ptr), 0);
    assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x100, 6, 1), E_INVALIDARG);
}

/// The context arrays and the heap exist once per process: tests that
/// allocate from them run one at a time (a concurrent allocation could
/// take a freed range a test expects back).
static CONTEXT_TESTS: Mutex<()> = Mutex::new(());

#[test]
fn heap_reuses_freed_addresses() {
    let _serial = lock(&CONTEXT_TESTS);
    let (mut a, mut b, mut c) = (
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
    );
    let (mut apu_a, mut apu_b, mut apu_c) = (0, 0, 0);
    assert_eq!(ApuAlloc(&mut a, &mut apu_a, 0x1000, 0x1000, 1), S_OK);
    assert_eq!(ApuAlloc(&mut b, &mut apu_b, 0x1000, 0x1000, 1), S_OK);
    ApuFree(a);
    assert_eq!(ApuAlloc(&mut c, &mut apu_c, 0x800, 0x800, 1), S_OK);
    // The freed range is free again, whichever part `c` took.
    assert!(
        lock(&HEAP)
            .free
            .iter()
            .any(|(&s, &e)| s <= apu_a + 0x800 && apu_a + 0x1000 <= e)
            || apu_c == apu_a
    );
    assert_eq!(
        ApuMapApuAddress(apu_b + 8),
        b.cast::<u8>().wrapping_add(8).cast()
    );
    assert!(ApuMapApuAddress(0).is_null());
    assert_eq!(
        ApuCreateHeap(64 << 20, 0),
        0x8ACA_0001_u32 as i32,
        "too late"
    );
    ApuFree(b);
    ApuFree(c);
}

/// The state of each heap counts what was allocated from it. (Other
/// tests share the heap, so the counts are lower bounds.)
#[test]
fn heap_state_counts_each_heap() {
    let _serial = lock(&CONTEXT_TESTS);
    let mut ptr = std::ptr::null_mut();
    assert_eq!(ApuAlloc(&mut ptr, std::ptr::null_mut(), 100, 64, 2), S_OK);
    let mut state = ApuHeapState::default();
    assert_eq!(ApuHeapGetState(&mut state, 2), S_OK);
    assert!(state.allocations >= 1 && state.bytes_allocated >= 100, "{state:?}");
    assert_eq!(ApuHeapGetState(&mut state, 3), E_INVALIDARG);
    assert_eq!(ApuHeapGetState(std::ptr::null_mut(), 1), E_INVALIDARG);
    assert_eq!(size_of::<ApuHeapState>(), 20);
    ApuFree(ptr);
}

/// Two packets of three silent mono frames each: a fixed one-subframe
/// layout, no transmitted coefficients.
fn silent_stream() -> Vec<u8> {
    let mut data = vec![0xffu8; 2 * xma::PACKET_BYTES];
    let mut put = |at: usize, value: u32, width: usize| {
        for i in 0..width {
            let (p, bit) = (at + i, (value >> (width - 1 - i)) & 1);
            data[p / 8] = (data[p / 8] & !(0x80 >> (p % 8))) | ((bit as u8) << (7 - p % 8));
        }
    };
    for packet in 0..2 {
        let base = packet * xma::PACKET_BYTES * 8;
        put(base, 3 << 26, 32);
        for frame in 0..3 {
            let at = base + 32 + frame * 31;
            put(at, 31, 15); // length
            put(at + 15, 0b10, 2); // fixed layout, one 512-sample subframe
            put(at + 17, 0, 8 + 1 + 3 + 2); // gain, no trim, empty subframe
        }
    }
    data
}

fn observed_context(index: u32) -> ContextWords {
    let xma = xma();
    let ring = lock(&xma.slots[index as usize].ring);
    xma.context(index).unwrap().snapshot(&ring)
}

fn set_context_field(index: u32, word: usize, shift: u32, bits: u32, value: u32) {
    let xma = xma();
    let _ring = lock(&xma.slots[index as usize].ring);
    xma.context(index).unwrap().set_field(word, shift, bits, value);
}

struct TestGate;

impl TestGate {
    fn set(site: &'static str, barrier: Option<std::sync::Arc<std::sync::Barrier>>) {
        TEST_GATES.with(|gates| {
            let mut gates = gates.borrow_mut();
            match barrier {
                Some(b) => {
                    gates.insert(site, b);
                }
                None => {
                    gates.remove(site);
                }
            }
        });
    }

    fn pause(site: &'static str) {
        let barrier = TEST_GATES.with(|gates| gates.borrow().get(site).cloned());
        if let Some(b) = barrier {
            b.wait();
        }
    }

    fn clear() {
        TEST_GATES.with(|gates| gates.borrow_mut().clear());
    }
}

thread_local! {
    static TEST_GATES: std::cell::RefCell<BTreeMap<&'static str, std::sync::Arc<std::sync::Barrier>>> =
        const { std::cell::RefCell::new(BTreeMap::new()) };
}

struct HostAllocHookGuard;

impl HostAllocHookGuard {
    fn install(hook: HostAllocHook) -> Self {
        *lock(&HOST_ALLOC_HOOK) = Some(hook);
        Self
    }
}

impl Drop for HostAllocHookGuard {
    fn drop(&mut self) {
        *lock(&HOST_ALLOC_HOOK) = None;
    }
}

fn assert_lease_refused(op: impl FnOnce() -> bool) {
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(op));
    if cfg!(debug_assertions) {
        assert!(outcome.is_err(), "expected debug_assert on invalid lease subrange");
    } else {
        assert_eq!(outcome.unwrap(), false, "expected false refusal on invalid lease subrange");
    }
}

#[test]
fn old_backing_outlives_free_single_thread() {
    let _serial = lock(&CONTEXT_TESTS);
    let (mut ptr_a, mut apu_a) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut ptr_a, &mut apu_a, 0x1000, 0x1000, 1), S_OK);
    let lease_a = heap_lease(apu_a, 0x1000).expect("lease A");
    assert_eq!(lease_a.len(), 0x1000);
    assert!(lease_a.fill(0, 0x1000, 0x11));
    let gen_a = lease_a.generation();
    let drops_before = BACKING_DROPS.load(Ordering::Relaxed);

    ApuFree(ptr_a);
    assert_eq!(BACKING_DROPS.load(Ordering::Relaxed), drops_before);
    assert!(heap_lease(apu_a, 0x1000).is_none());

    let (mut ptr_b, mut apu_b) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut ptr_b, &mut apu_b, 0x1000, 0x1000, 1), S_OK);
    assert_eq!(apu_b, apu_a, "freed APU range should be reused");
    assert_ne!(ptr_b, ptr_a, "old backing must retain its host allocation while leased");
    let lease_b = heap_lease(apu_b, 0x1000).expect("lease B");
    assert!(lease_b.generation() > gen_a);
    assert!(lease_b.fill(0, 0x1000, 0xAA));

    let old_payload = vec![0xCCu8; 0x1000];
    assert!(lease_a.write_from(0, &old_payload));
    let mut check_b = vec![0u8; 0x1000];
    assert!(lease_b.read_into(0, &mut check_b));
    assert!(check_b.iter().all(|&b| b == 0xAA), "old lease write must not touch new backing");
    assert_eq!(BACKING_DROPS.load(Ordering::Relaxed), drops_before);

    drop(lease_a);
    assert_eq!(BACKING_DROPS.load(Ordering::Relaxed), drops_before + 1);

    drop(lease_b);
    ApuFree(ptr_b);
    assert_eq!(BACKING_DROPS.load(Ordering::Relaxed), drops_before + 2);
}

#[test]
fn old_backing_outlives_free_two_threads_gated() {
    let _serial = lock(&CONTEXT_TESTS);
    let (mut ptr_a, mut apu_a) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut ptr_a, &mut apu_a, 0x1000, 0x1000, 1), S_OK);
    let drops_before = BACKING_DROPS.load(Ordering::Relaxed);

    let b_lease_taken = std::sync::Arc::new(std::sync::Barrier::new(2));
    let b_before_write = std::sync::Arc::new(std::sync::Barrier::new(2));
    let b_after_write = std::sync::Arc::new(std::sync::Barrier::new(2));
    let b_before_drop = std::sync::Arc::new(std::sync::Barrier::new(2));
    let b_after_drop = std::sync::Arc::new(std::sync::Barrier::new(2));

    let g1 = b_lease_taken.clone();
    let g2 = b_before_write.clone();
    let g3 = b_after_write.clone();
    let g4 = b_before_drop.clone();
    let g5 = b_after_drop.clone();

    let decoder = std::thread::spawn(move || {
        TestGate::set("lease_taken", Some(g1));
        TestGate::set("before_write", Some(g2));
        TestGate::set("after_write", Some(g3));
        TestGate::set("before_drop", Some(g4));
        TestGate::set("after_drop", Some(g5));

        let lease = heap_lease(apu_a, 0x1000).expect("decoder lease");
        let gen_a = lease.generation();
        TestGate::pause("lease_taken");

        TestGate::pause("before_write");
        let payload = vec![0x5Au8; 0x1000];
        assert!(lease.write_from(0, &payload));
        let mut readback = vec![0u8; 0x1000];
        assert!(lease.read_into(0, &mut readback));
        assert!(readback.iter().all(|&b| b == 0x5A));
        TestGate::pause("after_write");

        TestGate::pause("before_drop");
        assert!(lease.fill(0, 0x1000, 0xEE));
        drop(lease);
        TestGate::pause("after_drop");
        TestGate::clear();
        gen_a
    });

    b_lease_taken.wait();
    ApuFree(ptr_a);
    assert_eq!(BACKING_DROPS.load(Ordering::Relaxed), drops_before);
    assert!(heap_lease(apu_a, 0x1000).is_none());
    b_before_write.wait();

    b_after_write.wait();
    let (mut ptr_b, mut apu_b) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut ptr_b, &mut apu_b, 0x1000, 0x1000, 1), S_OK);
    assert_eq!(apu_b, apu_a);
    assert_ne!(ptr_b, ptr_a);
    let lease_b = heap_lease(apu_b, 0x1000).expect("realloc lease");
    assert!(lease_b.fill(0, 0x1000, 0x33));
    assert_eq!(BACKING_DROPS.load(Ordering::Relaxed), drops_before);
    b_before_drop.wait();

    b_after_drop.wait();
    let gen_a = decoder.join().unwrap();
    assert!(lease_b.generation() > gen_a);
    assert_eq!(BACKING_DROPS.load(Ordering::Relaxed), drops_before + 1);
    let mut check_b = vec![0u8; 0x1000];
    assert!(lease_b.read_into(0, &mut check_b));
    assert!(check_b.iter().all(|&b| b == 0x33));

    drop(lease_b);
    ApuFree(ptr_b);
    assert_eq!(BACKING_DROPS.load(Ordering::Relaxed), drops_before + 2);
}

#[test]
fn alloc_lock_free_during_host_alloc() {
    static SUCCESS_CALLS: AtomicU64 = AtomicU64::new(0);
    static FAIL_CALLS: AtomicU64 = AtomicU64::new(0);

    fn asserting_alloc(layout: Layout) -> *mut u8 {
        assert!(HEAP.try_lock().is_ok(), "HEAP mutex must not be held during host allocation");
        SUCCESS_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `layout` has non-zero size.
        unsafe { std::alloc::alloc_zeroed(layout) }
    }

    fn asserting_oom(_layout: Layout) -> *mut u8 {
        assert!(HEAP.try_lock().is_ok(), "HEAP mutex must not be held during failed host allocation");
        FAIL_CALLS.fetch_add(1, Ordering::Relaxed);
        std::ptr::null_mut()
    }

    let _serial = lock(&CONTEXT_TESTS);
    let before_ok = SUCCESS_CALLS.load(Ordering::Relaxed);
    let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
    {
        let _guard = HostAllocHookGuard::install(asserting_alloc);
        assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x1000, 0x100, 1), S_OK);
    }
    assert_eq!(SUCCESS_CALLS.load(Ordering::Relaxed), before_ok + 1);

    let before_fail = FAIL_CALLS.load(Ordering::Relaxed);
    let (mut fail_ptr, mut fail_apu) = (std::ptr::null_mut(), 0);
    {
        let _guard = HostAllocHookGuard::install(asserting_oom);
        assert_eq!(ApuAlloc(&mut fail_ptr, &mut fail_apu, 0x1000, 0x100, 1), E_OUTOFMEMORY);
    }
    assert_eq!(FAIL_CALLS.load(Ordering::Relaxed), before_fail + 1);
    assert!(fail_ptr.is_null());

    ApuFree(ptr);
}

#[test]
fn lease_subrange_alignment_and_bounds_are_enforced() {
    let _serial = lock(&CONTEXT_TESTS);
    let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut ptr, &mut apu, 64, 64, 1), S_OK);

    let unaligned0 = apu_lease_unaligned_count();
    let oob0 = apu_lease_oob_count();
    assert!(heap_lease(apu + 1, 16).is_none());
    assert!(heap_lease(apu, 6).is_none());
    assert_eq!(apu_lease_unaligned_count(), unaligned0 + 2);
    assert!(heap_lease(apu + 48, 32).is_none());
    assert_eq!(apu_lease_oob_count(), oob0 + 1);

    let lease = heap_lease(apu, 64).expect("aligned in-bounds lease");
    assert!(lease.fill(0, 64, 0xA5));

    let mut dst = [0x11u8; 8];
    let src = [0x22u8; 8];

    let u = apu_lease_unaligned_count();
    assert_lease_refused(|| lease.read_into(1, &mut dst[..4]));
    assert_lease_refused(|| lease.read_into(0, &mut dst[..6]));
    assert_lease_refused(|| lease.write_from(2, &src[..4]));
    assert_lease_refused(|| lease.write_from(0, &src[..6]));
    assert_lease_refused(|| lease.fill(3, 4, 0x99));
    assert_lease_refused(|| lease.fill(0, 2, 0x99));
    assert_eq!(apu_lease_unaligned_count(), u + 6);
    assert!(dst.iter().all(|&b| b == 0x11), "refused read must not modify dst");

    let o = apu_lease_oob_count();
    assert_lease_refused(|| lease.read_into(60, &mut dst[..8]));
    assert_lease_refused(|| lease.read_into(usize::MAX - 3, &mut dst[..8]));
    assert_lease_refused(|| lease.write_from(60, &src[..8]));
    assert_lease_refused(|| lease.write_from(usize::MAX - 3, &src[..8]));
    assert_lease_refused(|| lease.fill(60, 8, 0x99));
    assert_lease_refused(|| lease.fill(usize::MAX - 3, 8, 0x99));
    assert_eq!(apu_lease_oob_count(), o + 6);

    let mut whole = [0u8; 64];
    assert!(lease.read_into(0, &mut whole));
    assert!(whole.iter().all(|&b| b == 0xA5), "refused writes and fills must not mutate guest memory");

    assert!(lease.write_from(4, &src));
    assert!(lease.fill(16, 12, 0x5A));
    assert!(lease.read_into(0, &mut whole));
    assert_eq!(&whole[0..4], &[0xA5; 4]);
    assert_eq!(&whole[4..12], &[0x22; 8]);
    assert_eq!(&whole[12..16], &[0xA5; 4]);
    assert_eq!(&whole[16..28], &[0x5A; 12]);
    assert_eq!(&whole[28..64], &[0xA5; 36]);

    drop(lease);
    ApuFree(ptr);
}

#[test]
fn unaligned_carry_marker_refused_symmetrically() {
    let _serial = lock(&CONTEXT_TESTS);
    let decoder = xma::Decoder::new(1, 48_000);
    let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut ptr, &mut apu, 64, 64, 2), S_OK);
    // SAFETY: 64 bytes were just allocated.
    unsafe { ptr.cast::<u8>().write_bytes(0x77, 64) };

    let mut unaligned_words = [0u32; 16];
    unaligned_words[1] = 3 << 27;
    unaligned_words[8] = apu + 2;
    let unaligned_ctx = ContextWords(unaligned_words);

    let before = apu_carry_unaligned_count();
    assert!(!save_carry(unaligned_ctx, &decoder));
    assert_eq!(apu_carry_unaligned_count(), before + 1);
    // SAFETY: 64 bytes belong to this test block.
    let raw = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), 64) };
    assert!(raw.iter().all(|&b| b == 0x77), "refused save_carry must not write");

    let mut aligned_words = [0u32; 16];
    aligned_words[1] = 3 << 27;
    aligned_words[8] = apu + 4;
    let aligned_ctx = ContextWords(aligned_words);
    assert!(save_carry(aligned_ctx, &decoder));
    let mut fake_mark = [0u8; CARRY_MARK_BYTES];
    // SAFETY: `4..20` and `34..50` are inside the 64-byte allocation.
    unsafe {
        std::ptr::copy_nonoverlapping(ptr.cast::<u8>().add(4), fake_mark.as_mut_ptr(), CARRY_MARK_BYTES);
        std::ptr::copy_nonoverlapping(fake_mark.as_ptr(), ptr.cast::<u8>().add(34), CARRY_MARK_BYTES);
    }

    let mut unaligned_resume_words = [0u32; 16];
    unaligned_resume_words[1] = 3 << 27;
    unaligned_resume_words[8] = apu + 34;
    let unaligned_resume_ctx = ContextWords(unaligned_resume_words);
    assert!(resume_carry(unaligned_resume_ctx, 1, 48_000).is_none());
    assert_eq!(apu_carry_unaligned_count(), before + 2);
    // SAFETY: `34..50` is inside the 64-byte allocation.
    let after = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>().add(34), CARRY_MARK_BYTES) };
    assert_eq!(after, &fake_mark, "refused resume_carry must not clear or widen-RMW");

    assert!(resume_carry(aligned_ctx, 1, 48_000).is_some());
    assert!(resume_carry(aligned_ctx, 1, 48_000).is_none());

    ApuFree(ptr);
}

#[test]
fn lease_copy_throughput() {
    const LEN: usize = 64 * 1024;
    let _serial = lock(&CONTEXT_TESTS);
    let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut ptr, &mut apu, LEN as u32, 0x1000, 1), S_OK);
    let lease = heap_lease(apu, LEN).expect("64 KiB lease");
    let src: Vec<u8> = (0..LEN).map(|i| (i.wrapping_mul(31) ^ (i >> 3)) as u8).collect();
    assert!(lease.write_from(0, &src));
    let mut dst = vec![0u8; LEN];

    let warmup = if cfg!(debug_assertions) { 4 } else { 32 };
    for _ in 0..warmup {
        assert!(lease.read_into(0, std::hint::black_box(&mut dst)));
    }
    assert_eq!(dst, src);

    let iters: usize = if cfg!(debug_assertions) { 64 } else { 4096 };
    let started = Instant::now();
    let mut checksum = 0u64;
    for _ in 0..iters {
        assert!(lease.read_into(0, std::hint::black_box(&mut dst)));
        checksum = checksum.wrapping_add(u64::from(std::hint::black_box(dst[0])));
    }
    let elapsed = started.elapsed();
    assert_eq!(checksum, u64::from(src[0]) * iters as u64);
    let gb_per_sec = (LEN * iters) as f64 / elapsed.as_secs_f64() / 1e9;
    eprintln!("lease_copy_throughput: {gb_per_sec:.2} GB/s ({iters} x 64 KiB in {elapsed:?})");
    #[cfg(not(debug_assertions))]
    assert!(gb_per_sec >= 4.0, "64 KiB read_into throughput {gb_per_sec:.2} GB/s < 4.0 GB/s");

    drop(lease);
    ApuFree(ptr);
}

#[test]
fn xma_decode_block_microbench() {
    let _serial = lock(&CONTEXT_TESTS);
    let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
    let stream = silent_stream();
    let in_lease = heap_lease(input_apu, stream.len()).expect("input lease");
    assert!(in_lease.write_from(0, &stream));
    drop(in_lease);

    let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut output, &mut output_apu, 4 * BLOCK_BYTES as u32, 256, 2), S_OK);
    let mut words = [0u32; 16];
    let context = Context(words.as_mut_ptr());
    context.set(0, 2 | 255 << 12 | 1 << 20 | 4 << 22);
    context.set(1, 1 << 31 | 3 << 27);
    context.set(2, 32);
    context.set(3, 32);
    context.set(4, (xma::PACKET_BYTES * 8 + 32 + 2 * 31) as u32);
    context.set(5, input_apu);
    context.set(7, output_apu);

    let mut voice = Voice {
        decoder: None,
        pcm: VecDeque::with_capacity(xma::FRAME_SAMPLES),
        scratch: Vec::with_capacity(xma::FRAME_SAMPLES),
        frame_buf: Vec::with_capacity(xma::PACKET_BYTES),
        skip: 0,
        ended: false,
        trace: Trace {
            since: Instant::now(),
            produced: 0,
            frames: 0,
            bad_frames: 0,
            peak: 0,
            ended_ms: None,
        },
    };
    let ring = Mutex::new(Taken::default());
    let blocks: usize = if cfg!(debug_assertions) { 128 } else { 4096 };
    let started = Instant::now();
    for _ in 0..blocks {
        if context.field(1, 31, 1) == 0 {
            let _ring = lock(&ring);
            context.set_field(9, 0, 5, context.field(0, 27, 5));
            context.set_field(1, 31, 1, 1);
        }
        assert!(step(context, &mut voice, &ring));
    }
    let elapsed = started.elapsed();
    let us_per_block = elapsed.as_secs_f64() * 1e6 / blocks as f64;
    eprintln!("xma_decode_block_microbench: {us_per_block:.2} us/block ({blocks} blocks in {elapsed:?})");
    assert_eq!(voice.trace.produced, blocks * SAMPLES_PER_BLOCK);
    #[cfg(not(debug_assertions))]
    assert!(us_per_block < 50.0, "XMA decode block {us_per_block:.2} us/block exceeded 50 us budget");

    ApuFree(input);
    ApuFree(output);
}

#[test]
fn read_frame_from_lease_matches_full_slice_parity() {
    const TOTAL_PACKETS: usize = 256;
    const PKT_BITS: usize = xma::PACKET_BYTES * 8;
    let _serial = lock(&CONTEXT_TESTS);
    let mut full = vec![0xffu8; TOTAL_PACKETS * xma::PACKET_BYTES];
    let put = |buf: &mut [u8], at: usize, value: u32, width: usize| {
        for i in 0..width {
            let (p, bit) = (at + i, (value >> (width - 1 - i)) & 1);
            buf[p / 8] = (buf[p / 8] & !(0x80 >> (p % 8))) | ((bit as u8) << (7 - p % 8));
        }
    };
    let set_hdr = |buf: &mut [u8], pkt: usize, frames: u32, first_bit: u32, skip: u32| {
        let h = (frames << 26) | ((first_bit & 0x7fff) << 11) | (skip & 0xff);
        buf[pkt * xma::PACKET_BYTES..pkt * xma::PACKET_BYTES + 4].copy_from_slice(&h.to_be_bytes());
    };

    // Packet 0: 2 short frames then a 3rd frame whose 15-bit length crosses into packet 4 (skip=3).
    set_hdr(&mut full, 0, 3, 0, 3);
    put(&mut full, 32, 31, 15);
    put(&mut full, 32 + 15, 0b10, 2);
    put(&mut full, 32 + 17, 0, 14);
    let f2_len = PKT_BITS - (32 + 31) - 8;
    put(&mut full, 32 + 31, f2_len as u32, 15);
    let f3_start = PKT_BITS - 8;
    let f3_len = 16_400usize;
    let mut pos = f3_start;
    for i in 0..15 {
        if pos == PKT_BITS {
            pos = 4 * PKT_BITS + 32;
        }
        let bit = ((f3_len >> (14 - i)) & 1) as u32;
        put(&mut full, pos, bit, 1);
        pos += 1;
    }

    // Packet 4: continuation packet (frames=0) with skip=7 jumping to packet 12 (continuation) then packet 20.
    set_hdr(&mut full, 4, 0, 0, 7);
    set_hdr(&mut full, 12, 0, 0, 7);
    set_hdr(&mut full, 20, 2, 100, 199);
    let p20_f0 = 20 * PKT_BITS + 32 + 100;
    put(&mut full, p20_f0, 48, 15);
    put(&mut full, p20_f0 + 48, 64, 15);

    // Packet 220: final packet near the end of the 256-packet run.
    set_hdr(&mut full, 220, 1, 0, 0);
    put(&mut full, 220 * PKT_BITS + 32, 31, 15);

    let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut ptr, &mut apu, full.len() as u32, 0x800, 1), S_OK);
    let lease = heap_lease(apu, full.len()).expect("256-packet lease");
    assert!(lease.write_from(0, &full));

    let mut at = 0usize;
    let mut full_buf = Vec::new();
    let mut lease_buf = Vec::new();
    let mut count = 0usize;
    loop {
        let ref_at = if at < 32 {
            32 + xma::packet(&full, 0).map_or(0, |p| p.first_frame_bit as usize)
        } else {
            at
        };
        let expected = xma::read_frame_into(&full, ref_at, &mut full_buf);
        let actual = read_frame_from_lease(&lease, TOTAL_PACKETS, at, &mut lease_buf);
        assert_eq!(actual.is_some(), expected.is_some(), "frame {count} at={at}");
        let (Some(exp), Some(act)) = (expected, actual) else {
            break;
        };
        assert_eq!((act.bits, act.start, act.next), (exp.bits, exp.start, exp.next), "meta mismatch at frame {count}");
        assert_eq!(lease_buf, full_buf, "payload mismatch at frame {count}");
        count += 1;
        let Some(next) = act.next else {
            break;
        };
        at = next;
    }
    assert_eq!(count, 6, "expected all 6 frames across skipped/continuation packets");

    drop(lease);
    ApuFree(ptr);
}

#[test]
fn read_frame_from_lease_packet_boundary_respects_prev_skip() {
    const TOTAL_PACKETS: usize = 6;
    const PKT_BITS: usize = xma::PACKET_BYTES * 8;
    let _serial = lock(&CONTEXT_TESTS);
    let mut full = vec![0u8; TOTAL_PACKETS * xma::PACKET_BYTES];
    let put = |buf: &mut [u8], at: usize, value: u32, width: usize| {
        for i in 0..width {
            let (p, bit) = (at + i, (value >> (width - 1 - i)) & 1);
            buf[p / 8] = (buf[p / 8] & !(0x80 >> (p % 8))) | ((bit as u8) << (7 - p % 8));
        }
    };
    let set_hdr = |buf: &mut [u8], pkt: usize, frames: u32, first_bit: u32, skip: u32| {
        let h = (frames << 26) | ((first_bit & 0x7fff) << 11) | (skip & 0xff);
        buf[pkt * xma::PACKET_BYTES..pkt * xma::PACKET_BYTES + 4].copy_from_slice(&h.to_be_bytes());
    };

    // Packet 0 has skip=3; starting at PACKET_BITS must jump past decoy packet 1 into packet 4.
    set_hdr(&mut full, 0, 1, 0, 3);
    set_hdr(&mut full, 1, 1, 0, 0);
    put(&mut full, PKT_BITS + 32, 48, 15);
    put(&mut full, PKT_BITS + 47, 0xAAAA, 16);
    set_hdr(&mut full, 4, 2, 0, 0);
    put(&mut full, 4 * PKT_BITS + 32, 31, 15);
    put(&mut full, 4 * PKT_BITS + 47, 0x5555, 16);
    put(&mut full, 4 * PKT_BITS + 63, 31, 15);

    let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut ptr, &mut apu, full.len() as u32, 0x800, 1), S_OK);
    let lease = heap_lease(apu, full.len()).expect("6-packet lease");
    assert!(lease.write_from(0, &full));

    let mut full_buf = Vec::new();
    let mut lease_buf = Vec::new();
    let expected = xma::read_frame_into(&full, PKT_BITS, &mut full_buf).expect("ref frame at packet boundary");
    let actual = read_frame_from_lease(&lease, TOTAL_PACKETS, PKT_BITS, &mut lease_buf).expect("lease frame at packet boundary");
    assert_eq!((actual.bits, actual.start, actual.next), (expected.bits, expected.start, expected.next));
    assert_eq!(actual.bits, 31, "must decode packet 4 frame, not decoy packet 1");
    assert_eq!(lease_buf, full_buf);

    drop(lease);
    ApuFree(ptr);
}

#[test]
fn read_frame_from_lease_zero_forward_header_scan_on_same_packet_next() {
    const TOTAL_PACKETS: usize = 257;
    let _serial = lock(&CONTEXT_TESTS);
    let mut full = vec![0u8; TOTAL_PACKETS * xma::PACKET_BYTES];
    let put = |buf: &mut [u8], at: usize, value: u32, width: usize| {
        for i in 0..width {
            let (p, bit) = (at + i, (value >> (width - 1 - i)) & 1);
            buf[p / 8] = (buf[p / 8] & !(0x80 >> (p % 8))) | ((bit as u8) << (7 - p % 8));
        }
    };
    let h0: u32 = 2 << 26;
    full[..4].copy_from_slice(&h0.to_be_bytes());
    put(&mut full, 32, 31, 15);
    put(&mut full, 63, 31, 15);

    let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut ptr, &mut apu, full.len() as u32, 0x800, 1), S_OK);
    let lease = heap_lease(apu, full.len()).expect("257-packet lease");
    assert!(lease.write_from(0, &full));

    let mut full_buf = Vec::new();
    let mut lease_buf = Vec::new();
    let expected = xma::read_frame_into(&full, 32, &mut full_buf).expect("ref frame");
    let (actual, header_reads, packet_reads) = read_frame_from_lease_counted(&lease, TOTAL_PACKETS, 32, &mut lease_buf);
    let actual = actual.expect("lease frame");
    assert_eq!((actual.bits, actual.start, actual.next), (expected.bits, expected.start, expected.next));
    assert_eq!(actual.next, Some(63));
    assert_eq!(lease_buf, full_buf);
    assert_eq!(header_reads, 0, "must perform 0 forward header reads when next frame is in the same packet");
    assert_eq!(packet_reads, 1, "must load only packet 0 into the 1-packet cache");

    drop(lease);
    ApuFree(ptr);
}

#[test]
fn xma_decode_large_packet_run_is_constant_time() {
    let _serial = lock(&CONTEXT_TESTS);
    let run_bench = |total_packets: usize| -> f64 {
        let len = total_packets * xma::PACKET_BYTES;
        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, len as u32, 0x800, 1), S_OK);
        let base_stream = silent_stream();
        let in_lease = heap_lease(input_apu, len).expect("input lease");
        assert!(in_lease.write_from(0, &base_stream));
        drop(in_lease);

        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut output, &mut output_apu, 4 * BLOCK_BYTES as u32, 256, 2), S_OK);
        let mut words = [0u32; 16];
        let context = Context(words.as_mut_ptr());
        context.set(0, (total_packets as u32) | 255 << 12 | 1 << 20 | 4 << 22);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(2, 32);
        context.set(3, 32);
        context.set(4, (xma::PACKET_BYTES * 8 + 32 + 2 * 31) as u32);
        context.set(5, input_apu);
        context.set(7, output_apu);

        let mut voice = Voice {
            decoder: None,
            pcm: VecDeque::with_capacity(xma::FRAME_SAMPLES),
            scratch: Vec::with_capacity(xma::FRAME_SAMPLES),
            frame_buf: Vec::with_capacity(xma::PACKET_BYTES),
            skip: 0,
            ended: false,
            trace: Trace {
                since: Instant::now(),
                produced: 0,
                frames: 0,
                bad_frames: 0,
                peak: 0,
                ended_ms: None,
            },
        };
        let ring = Mutex::new(Taken::default());
        let blocks: usize = if cfg!(debug_assertions) { 128 } else { 4096 };
        let started = Instant::now();
        for _ in 0..blocks {
            if context.field(1, 31, 1) == 0 {
                let _ring = lock(&ring);
                context.set_field(9, 0, 5, context.field(0, 27, 5));
                context.set_field(1, 31, 1, 1);
            }
            assert!(step(context, &mut voice, &ring));
        }
        let elapsed = started.elapsed();
        assert_eq!(voice.trace.produced, blocks * SAMPLES_PER_BLOCK);
        ApuFree(input);
        ApuFree(output);
        elapsed.as_secs_f64() * 1e6 / blocks as f64
    };

    let small_us = run_bench(2);
    let large_us = run_bench(256);
    eprintln!("xma_decode_large_packet_run: 2-pkt={small_us:.2} us/block, 256-pkt={large_us:.2} us/block");
    #[cfg(not(debug_assertions))]
    assert!(
        large_us < small_us.max(0.5) * 2.5,
        "256-packet decode ({large_us:.2} us/block) scaled with total run length vs 2-packet ({small_us:.2} us/block)"
    );
}

#[test]
fn acp_notification_uses_checked_heap_lease() {
    let _serial = lock(&CONTEXT_TESTS);
    let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut ptr, &mut apu, 64, 64, 1), S_OK);
    let mut acp = std::ptr::null_mut();
    assert_eq!(AcpHalCreate(&mut acp), S_OK);
    // SAFETY: `acp` was just created by `AcpHalCreate`.
    let m = unsafe { (*acp).vtable };
    assert_eq!((m.connect)(acp, 16, 16), S_OK);

    assert_eq!((m.submit)(acp, LOAD_FLOWGRAPH, 1, u32::MAX, std::ptr::null(), apu + 4), S_OK);
    let lease = heap_lease(apu, 64).expect("notification block lease");
    let mut buf = [0u8; 16];
    assert!(lease.read_into(0, &mut buf));
    assert_eq!(&buf[0..4], &[0; 4]);
    assert_eq!(u32::from_le_bytes(buf[4..8].try_into().unwrap()), 1);
    assert_eq!(&buf[8..16], &[0; 8]);

    let unaligned_before = apu_lease_unaligned_count();
    assert_eq!((m.submit)(acp, LOAD_FLOWGRAPH, 2, u32::MAX, std::ptr::null(), apu + 10), S_OK);
    assert_eq!(apu_lease_unaligned_count(), unaligned_before + 1);
    assert!(lease.read_into(0, &mut buf));
    assert_eq!(&buf[8..16], &[0; 8], "refused unaligned notification must not write");

    drop(lease);
    (m.release)(acp);
    ApuFree(ptr);
}

#[test]
fn resume_carry_serializes_with_save_carry() {
    let _serial = lock(&CONTEXT_TESTS);
    let decoder = xma::Decoder::new(1, 48_000);
    let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut ptr, &mut apu, 64, 64, 2), S_OK);
    let mut words = [0u32; 16];
    words[1] = 3 << 27;
    words[8] = apu;
    let ctx = ContextWords(words);
    assert!(save_carry(ctx, &decoder));

    let carries_guard = lock(&CARRIES);
    let entered = std::sync::Arc::new(std::sync::Barrier::new(2));
    let entered_worker = entered.clone();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        entered_worker.wait();
        let resumed = resume_carry(ctx, 1, 48_000).is_some();
        let _ = done_tx.send(resumed);
    });
    entered.wait();
    assert!(
        done_rx.recv_timeout(std::time::Duration::from_millis(20)).is_err(),
        "resume_carry must wait for CARRIES before reading or clearing the marker"
    );
    let lease = heap_lease(apu, CARRY_MARK_BYTES).expect("carry lease");
    let mut marker = [0u8; CARRY_MARK_BYTES];
    assert!(lease.read_into(0, &mut marker));
    assert_eq!(&marker[..4], &CARRY_TAG, "marker must remain intact while CARRIES is held");
    drop(lease);
    drop(carries_guard);

    assert_eq!(done_rx.recv_timeout(std::time::Duration::from_secs(5)).ok(), Some(true));
    worker.join().unwrap();
    ApuFree(ptr);
}

/// The count a fault counter shows in the X1 registry, 0 while it is absent.
fn fault_count(subsystem: &str, name: &str) -> u64 {
    vesuvite_core::faults::snapshot_nonzero()
        .iter()
        .find(|row| row.subsystem == subsystem && row.name == name)
        .map_or(0, |row| row.count)
}

const UNMAPPED_APU: u32 = 0x7fff_f000;

/// A finished voice holding `blocks` blocks of silence.
fn voice_with_blocks(blocks: usize) -> Voice {
    Voice {
        decoder: None,
        pcm: std::iter::repeat_n(0, blocks * SAMPLES_PER_BLOCK).collect(),
        scratch: Vec::new(),
        frame_buf: Vec::new(),
        skip: 0,
        ended: true,
        trace: Trace {
            since: Instant::now(),
            produced: 0,
            frames: 0,
            bad_frames: 0,
            peak: 0,
            ended_ms: None,
        },
    }
}

#[test]
fn freeing_an_unknown_pointer_is_counted_and_null_is_not() {
    let _serial = lock(&CONTEXT_TESTS);
    let before = fault_count("hle.apu_heap", "free_unknown");
    ApuFree(std::ptr::null_mut());
    assert_eq!(fault_count("hle.apu_heap", "free_unknown"), before, "freeing null is legitimate");
    ApuFree(0x10 as *mut c_void);
    assert!(fault_count("hle.apu_heap", "free_unknown") > before);
}

#[test]
fn heap_refusals_reach_the_fault_registry() {
    fn refuse(_layout: Layout) -> *mut u8 {
        std::ptr::null_mut()
    }
    let _serial = lock(&CONTEXT_TESTS);
    let host_before = fault_count("hle.apu_heap", "host_alloc_refused");
    let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
    {
        let _guard = HostAllocHookGuard::install(refuse);
        assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x1000, 0x100, 1), E_OUTOFMEMORY);
    }
    assert!(fault_count("hle.apu_heap", "host_alloc_refused") > host_before);
    let range_before = fault_count("hle.apu_heap", "no_device_range");
    let Err(refusal) = heap_alloc(1usize << 32, 16, false) else {
        panic!("a block past the 32-bit device space must be refused");
    };
    assert!(matches!(refusal, HeapRefusal::NoDeviceRange { .. }));
    refusal.report();
    assert!(fault_count("hle.apu_heap", "no_device_range") > range_before);
}

#[test]
fn unmapped_leases_reach_the_fault_registry() {
    let _serial = lock(&CONTEXT_TESTS);
    let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x100, 128, 1), S_OK);
    let before = fault_count("hle.apu", "lease_unmapped");
    assert!(heap_lease(0x10, 4).is_none(), "below every block");
    let after_below = fault_count("hle.apu", "lease_unmapped");
    assert!(after_below > before);
    let past_end = apu + 0x100;
    assert!(heap_unmap(past_end).is_none(), "nothing else starts at the block's end");
    assert!(heap_lease(past_end, 4).is_none(), "past the block's end");
    assert!(fault_count("hle.apu", "lease_unmapped") > after_below);
    assert!(heap_lease(apu, 4).is_some(), "a mapped lease is not a fault");
    ApuFree(ptr);
}

#[test]
fn coprocessor_command_without_data_and_unmapped_notification_are_counted() {
    let mut acp = std::ptr::null_mut();
    assert_eq!(AcpHalCreate(&mut acp), S_OK);
    // SAFETY: `acp` was just created by `AcpHalCreate`.
    let m = unsafe { (*acp).vtable };
    assert_eq!((m.connect)(acp, 16, 16), S_OK);

    let no_data = fault_count("hle.acp", "command_without_data");
    assert_eq!((m.submit)(acp, REGISTER_MESSAGES, 0, u32::MAX, std::ptr::null(), 0), S_OK);
    assert!(fault_count("hle.acp", "command_without_data") > no_data);

    let unmapped = fault_count("hle.acp", "notification_unmapped");
    let words = [COMMAND_COMPLETED, 0];
    assert_eq!(
        (m.submit)(acp, REGISTER_MESSAGES, 0, u32::MAX, words.as_ptr().cast(), UNMAPPED_APU),
        S_OK
    );
    assert!(fault_count("hle.acp", "notification_unmapped") > unmapped);
    (m.release)(acp);
}

#[test]
fn full_coprocessor_queue_counts_dropped_messages() {
    let mut acp = std::ptr::null_mut();
    assert_eq!(AcpHalCreate(&mut acp), S_OK);
    // SAFETY: `acp` was just created by `AcpHalCreate`.
    let m = unsafe { (*acp).vtable };
    assert_eq!((m.connect)(acp, 16, 1), S_OK);
    let words = [COMMAND_COMPLETED, 0];
    assert_eq!(
        (m.submit)(acp, REGISTER_MESSAGES, 0, u32::MAX, words.as_ptr().cast(), 0),
        S_OK
    );
    let before = fault_count("hle.acp", "message_dropped");
    for id in 1..=3 {
        assert_eq!((m.submit)(acp, LOAD_FLOWGRAPH, id, u32::MAX, words.as_ptr().cast(), 0), S_OK);
    }
    assert!(fault_count("hle.acp", "message_dropped") >= before + 2);
    (m.release)(acp);
}

#[test]
fn xma_bad_context_index_is_counted() {
    let before = fault_count("hle.xma", "bad_context_index");
    assert!(xma_command(DISABLE_XMA, |_| Some(u32::MAX)));
    let named = fault_count("hle.xma", "bad_context_index");
    assert!(named > before);
    assert!(xma_command(ENABLE_XMA, |_| None));
    assert!(fault_count("hle.xma", "bad_context_index") > named, "a command without an index is bad too");
}

#[test]
fn xma_unmapped_output_ring_and_input_are_counted() {
    let _serial = lock(&CONTEXT_TESTS);
    let mut words = [0u32; 16];
    let state = Xma { array: words.as_mut_ptr() as usize, slots: vec![Slot::default()] };
    let context = state.context(0).unwrap();
    context.set(0, 4 << 22);
    context.set(1, 1 << 31);
    context.set(7, UNMAPPED_APU);
    let ring = &state.slots[0].ring;

    let output_before = fault_count("hle.xma", "output_unmapped");
    let mut voice = voice_with_blocks(1);
    assert!(!step(context, &mut voice, ring), "a block for an unmapped ring is not published");
    assert!(fault_count("hle.xma", "output_unmapped") > output_before);
    assert_eq!(voice.pcm.len(), SAMPLES_PER_BLOCK, "nothing was taken from the voice");

    let input_before = fault_count("hle.xma", "input_unmapped");
    context.set(0, 2 | 1 << 20 | 4 << 22);
    context.set(5, UNMAPPED_APU);
    let mut voice = voice_with_blocks(0);
    voice.ended = false;
    assert!(!step(context, &mut voice, ring));
    assert!(fault_count("hle.xma", "input_unmapped") > input_before);
    assert_eq!(context.snapshot(&lock(ring)).field(0, 20, 2), 0, "the unmapped input is dropped");
}

mod contexts_carry;
mod loops_queues;
mod rings;
